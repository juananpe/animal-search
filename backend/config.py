"""Configuración central del proyecto.

Carga variables de entorno desde .env (si existe) y expone constantes
tipadas para el resto del backend. Nada más debe leer os.environ directamente.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del proyecto: carpeta que contiene backend/, frontend/, data/...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Carga .env desde la raíz del proyecto.
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(value: str) -> Path:
    """Convierte una ruta relativa del .env en absoluta respecto a la raíz."""
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


# --- OpenRouter ---
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
).rstrip("/")
GEMINI_EMBEDDING_MODEL: str = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "google/gemini-embedding-2"
)

# Dimensión de salida opcional (Gemini Embedding 2 admite 128–3072).
# Si está vacío, se usa la dimensión nativa del modelo (3072).
# IMPORTANTE: texto e imagen deben usar siempre la misma dimensión.
_dim = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
EMBEDDING_DIMENSIONS: int | None = int(_dim) if _dim else None

# Task types opcionales (mejoran la precisión de retrieval según el cookbook
# de Gemini Embedding 2: RETRIEVAL_DOCUMENT al indexar, RETRIEVAL_QUERY al
# consultar). Desactivado por defecto porque el endpoint OpenAI-compatible
# de OpenRouter no documenta este campo. Si se activa y la ingesta ya se
# hizo sin task types, hay que re-ingerir con --force.
USE_TASK_TYPES: bool = os.getenv("USE_TASK_TYPES", "false").lower() in {"1", "true", "yes"}

# --- ChromaDB ---
CHROMA_DB_PATH: Path = _resolve_path(os.getenv("CHROMA_DB_PATH", "./chroma_db"))
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "animal_images")

# --- Imágenes ---
IMAGE_DATA_PATH: Path = _resolve_path(os.getenv("IMAGE_DATA_PATH", "./data/images"))
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def validate_config() -> None:
    """Falla pronto y con un mensaje claro si falta configuración crítica."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY no está definida. "
            "Copia .env.example a .env y añade tu clave de OpenRouter."
        )
