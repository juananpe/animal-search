"""Capa de embeddings: ÚNICO punto del proyecto que habla con OpenRouter.

Verificado contra la documentación de OpenRouter (junio 2026) y contrastado
con el cookbook de Gemini Embedding 2 (buildfastwithai/gen-ai-experiments):

  * Endpoint:  POST {OPENROUTER_BASE_URL}/embeddings
               (https://openrouter.ai/api/v1/embeddings)
  * Formato:   compatible con la API de embeddings de OpenAI.
  * Texto:     "input" acepta un string o una lista de strings.
  * Imagen:    "input" acepta una lista de bloques multimodales:
                 {"content": [{"type": "image_url",
                               "image_url": {"url": "<url o data URI>"}}]}
  * Respuesta: {"data": [{"embedding": [floats...]}, ...], ...}
  * Modelo:    google/gemini-embedding-2 (multimodal, dims 128-3072 vía MRL,
               por defecto 3072; recomendadas 768 / 1536 / 3072).

Datos del modelo confirmados por el cookbook oficial de Gemini Embedding 2:

  * Imágenes admitidas: SOLO PNG y JPEG (hasta 6 por request). Por eso este
    módulo convierte .webp a JPEG en memoria antes de enviarlo.
  * Normalización (MRL): el vector de 3072 dims ya viene normalizado; las
    dimensiones reducidas NO, y deben normalizarse antes de usar coseno.
    Chroma en espacio coseno es invariante a escala, pero normalizamos aquí
    igualmente para que los vectores sean robustos ante cualquier backend.
  * Task types: RETRIEVAL_DOCUMENT (indexar) / RETRIEVAL_QUERY (consultar)
    mejoran la precisión; usar el mismo para ambos la reduce.
  * Los espacios de gemini-embedding-001 y gemini-embedding-2 son
    incompatibles: al cambiar de modelo hay que re-ingerir.

INCERTIDUMBRES documentadas (aisladas aquí a propósito):

  1. La doc de OpenRouter solo muestra image_url con URLs HTTPS públicas.
     Este módulo asume que el endpoint de embeddings acepta data URIs base64
     (como hace el API de chat de OpenRouter). Si fallara, solo hay que
     cambiar _image_payload().

  2. "dimensions" (nombre OpenAI) no está documentado explícitamente en
     OpenRouter; el API nativo de Gemini lo llama "output_dimensionality".
     Solo se envía si EMBEDDING_DIMENSIONS está definida; por defecto se
     omite y se usa la dimensión nativa (3072).

  3. "task_type" no existe en el formato OpenAI estándar. Si USE_TASK_TYPES
     está activado en el .env, se envía como campo extra confiando en que
     OpenRouter lo reenvíe al proveedor; si provoca un HTTP 400, desactívalo.

El resto del código solo debe importar embed_text() / embed_image().
"""

import base64
import io
import logging
import math
import mimetypes
from pathlib import Path
from typing import Any

import httpx

from . import config

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(60.0, connect=10.0)

# Formatos que el modelo acepta de forma nativa (PNG/JPEG según el cookbook).
_NATIVE_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


class EmbeddingError(RuntimeError):
    """Error al generar un embedding vía OpenRouter."""


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # Cabeceras opcionales de OpenRouter (atribución de la app).
        "HTTP-Referer": "http://localhost",
        "X-Title": "animal-semantic-search-poc",
    }


def _normalize(vector: list[float]) -> list[float]:
    """Normalización L2.

    Necesaria para dimensiones reducidas por MRL (< 3072), que el modelo NO
    devuelve normalizadas. Para 3072 dims es un no-op numérico (norma ~1).
    """
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        raise EmbeddingError("OpenRouter devolvió un vector nulo.")
    return [x / norm for x in vector]


def _post_embeddings(payload: dict[str, Any]) -> list[float]:
    """Llama al endpoint /embeddings y devuelve el primer vector validado."""
    url = f"{config.OPENROUTER_BASE_URL}/embeddings"
    try:
        response = httpx.post(url, headers=_headers(), json=payload, timeout=_TIMEOUT)
    except httpx.HTTPError as exc:
        raise EmbeddingError(f"Error de red llamando a OpenRouter: {exc}") from exc

    if response.status_code != 200:
        raise EmbeddingError(
            f"OpenRouter devolvió HTTP {response.status_code}: {response.text[:500]}"
        )

    try:
        data = response.json()
        embedding = data["data"][0]["embedding"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise EmbeddingError(
            f"Respuesta de OpenRouter con formato inesperado: {response.text[:500]}"
        ) from exc

    if not isinstance(embedding, list) or not embedding:
        raise EmbeddingError("OpenRouter devolvió un embedding vacío o inválido.")
    if not all(isinstance(x, (int, float)) for x in embedding[:10]):
        raise EmbeddingError("El embedding contiene valores no numéricos.")

    return _normalize([float(x) for x in embedding])


def _base_payload(task_type: str | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.GEMINI_EMBEDDING_MODEL,
        "encoding_format": "float",
    }
    if config.EMBEDDING_DIMENSIONS is not None:
        # Ver incertidumbre nº 2 en la cabecera del módulo.
        payload["dimensions"] = config.EMBEDDING_DIMENSIONS
    if config.USE_TASK_TYPES and task_type:
        # Ver incertidumbre nº 3 en la cabecera del módulo.
        payload["task_type"] = task_type
    return payload


def _image_to_data_uri(image_path: Path) -> str:
    """Codifica una imagen local como data URI base64 (ver incertidumbre nº 1).

    Gemini Embedding 2 solo admite PNG y JPEG, así que cualquier otro formato
    aceptado por la ingesta (.webp) se convierte a JPEG en memoria con Pillow.
    """
    suffix = image_path.suffix.lower()

    if suffix in _NATIVE_IMAGE_SUFFIXES:
        mime, _ = mimetypes.guess_type(image_path.name)
        raw = image_path.read_bytes()
        return f"data:{mime or 'image/jpeg'};base64,{base64.b64encode(raw).decode('ascii')}"

    # Conversión a JPEG para formatos no nativos del modelo (p. ej. webp).
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise EmbeddingError(
            f"{image_path.name} es {suffix} y el modelo solo admite PNG/JPEG. "
            "Instala Pillow (pip install pillow) para convertirla automáticamente."
        ) from exc

    logger.debug("Convirtiendo %s a JPEG (el modelo solo admite PNG/JPEG)", image_path.name)
    with Image.open(image_path) as img:
        buffer = io.BytesIO()
        img.convert("RGB").save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _image_payload(image_path: Path, task_type: str | None) -> dict[str, Any]:
    payload = _base_payload(task_type)
    payload["input"] = [
        {
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": _image_to_data_uri(image_path)},
                }
            ]
        }
    ]
    return payload


# ---------------------------------------------------------------------------
# API pública del módulo
# ---------------------------------------------------------------------------

def embed_text(text: str) -> list[float]:
    """Genera el embedding de una consulta de texto (task: RETRIEVAL_QUERY)."""
    text = text.strip()
    if not text:
        raise ValueError("La consulta de texto está vacía.")
    payload = _base_payload(task_type="RETRIEVAL_QUERY")
    payload["input"] = [text]
    return _post_embeddings(payload)


def embed_image(image_path: Path) -> list[float]:
    """Genera el embedding de una imagen a indexar (task: RETRIEVAL_DOCUMENT)."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")
    return _post_embeddings(_image_payload(image_path, task_type="RETRIEVAL_DOCUMENT"))


def embed_image_query(image_path: Path) -> list[float]:
    """Futuro: búsqueda imagen → imagen (task: RETRIEVAL_QUERY).

    Gemini Embedding 2 usa un espacio vectorial unificado; la diferencia con
    embed_image() es el task type, que distingue consulta de documento.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")
    return _post_embeddings(_image_payload(image_path, task_type="RETRIEVAL_QUERY"))
