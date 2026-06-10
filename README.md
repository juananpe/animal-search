# Archivo de fauna — búsqueda semántica de imágenes de animales

Prueba de concepto de búsqueda **texto → imagen** con embeddings multimodales:

- **Embeddings:** Gemini Embedding 2 (`google/gemini-embedding-2`) vía **OpenRouter**
- **Backend:** FastAPI + Python
- **Base vectorial:** ChromaDB persistente en disco
- **Frontend:** HTML + CSS + JavaScript vanilla (sin frameworks)
- Sin Docker; todo se ejecuta en local salvo las llamadas a OpenRouter.

## Arquitectura

```
Navegador (frontend/)                FastAPI (backend/main.py)
  fetch POST /search  ───────────►   embed_text(query)  ──► OpenRouter /embeddings
  <img src="/images/..">             chroma_store.query ──► ChromaDB (chroma_db/)
                                     GET /images/{path} ──► data/images/ (anti-traversal)

Ingesta (backend/ingest.py)
  recorre data/images/ ► embed_image() vía OpenRouter ► upsert en ChromaDB
```

Capas:

| Archivo | Responsabilidad |
|---|---|
| `backend/config.py` | Carga `.env` y expone configuración tipada |
| `backend/embeddings.py` | **Único** punto que llama a OpenRouter (`embed_text`, `embed_image`, futuro `embed_image_query`) |
| `backend/chroma_store.py` | Colección Chroma, inserciones, consultas, duplicados |
| `backend/ingest.py` | Script de ingesta incremental con logs |
| `backend/main.py` | API HTTP + servido de imágenes y frontend |
| `backend/schemas.py` | Modelos Pydantic de request/response |

## Estructura

```
project/
  backend/
    __init__.py  main.py  ingest.py  embeddings.py
    chroma_store.py  config.py  schemas.py
  frontend/
    index.html  styles.css  app.js
  data/images/        # subcarpetas por animal (las prepara otro agente)
  chroma_db/          # se genera con la ingesta
  .env.example
  requirements.txt
  README.md
```

## Notas sobre la API de OpenRouter (verificado junio 2026)

- Endpoint: `POST https://openrouter.ai/api/v1/embeddings`, formato OpenAI-compatible.
- Texto: `"input": ["mi consulta"]` → `data[0].embedding`.
- Imagen: `"input": [{"content": [{"type": "image_url", "image_url": {"url": ...}}]}]`.
- Modelo: `google/gemini-embedding-2` (multimodal, espacio unificado texto/imagen, salida 128–3072 dims, por defecto 3072).

**Datos del modelo confirmados por el cookbook de Gemini Embedding 2:**

- Imágenes admitidas: **solo PNG y JPEG** (hasta 6 por request). Por eso
  `embeddings.py` convierte `.webp` a JPEG en memoria (Pillow) antes de enviar.
- Normalización (MRL): el vector de 3072 dims llega normalizado; las dimensiones
  reducidas **no**. La capa de embeddings normaliza (L2) todos los vectores.
- Task types: `RETRIEVAL_DOCUMENT` (indexar) y `RETRIEVAL_QUERY` (consultar)
  mejoran la precisión. Opcional vía `USE_TASK_TYPES` (ver abajo).
- Los espacios de `gemini-embedding-001` y `gemini-embedding-2` son
  incompatibles: cambiar de modelo exige borrar `chroma_db/` y re-ingerir.

**Incertidumbres aisladas en `backend/embeddings.py`:**

1. La documentación solo muestra `image_url` con URLs HTTPS públicas; el envío de
   imágenes locales como *data URI* base64 (lo que hace este proyecto) no está
   confirmado explícitamente para el endpoint de embeddings, aunque sí funciona
   en el API de chat de OpenRouter. Si fallara, solo hay que tocar `_image_payload()`.
2. El parámetro `dimensions` no está documentado explícitamente en OpenRouter
   (el API nativo de Gemini lo llama `output_dimensionality`); por defecto se
   omite (`EMBEDDING_DIMENSIONS` vacío) y se usa la dimensión nativa.
3. `task_type` no existe en el formato OpenAI estándar. Con `USE_TASK_TYPES=true`
   se envía como campo extra confiando en que OpenRouter lo reenvíe al proveedor;
   está **desactivado por defecto**. Si lo activas y recibes HTTP 400, desactívalo.
   Si lo activas con datos ya ingeridos, re-ingiere con `--force` para que
   documentos y consultas usen embeddings coherentes.

## Puesta en marcha

### 1. Instalar dependencias

Requiere Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configurar `.env`

```bash
cp .env.example .env
```

Edita `.env` y pon tu clave de OpenRouter en `OPENROUTER_API_KEY`
(se crea en https://openrouter.ai/keys; necesita créditos).

### 3. Preparar `data/images/`

Otro agente dejará las imágenes; el formato esperado es una subcarpeta por animal:

```
data/images/
  dog/dog_001.jpg
  cat/cat_001.jpg
  tiger/tiger_001.jpg
```

Extensiones aceptadas: `.jpg`, `.jpeg`, `.png`, `.webp`.
El nombre de la subcarpeta se guarda como metadato `animal`.

### 4. Ejecutar la ingesta

```bash
python backend/ingest.py
```

- Es **incremental**: las imágenes ya indexadas se omiten (id = ruta relativa).
- `python backend/ingest.py --force` re-embebe todo (upsert, sin duplicar).
- Muestra progreso `[i/N]`, animal, dimensiones y resumen final.

### 5. Arrancar FastAPI

```bash
uvicorn backend.main:app --reload --port 8000
```

### 6. Abrir el frontend

Abre **http://localhost:8000/** — FastAPI sirve el frontend estático.
(También funciona abrir `frontend/index.html` directamente como archivo:
el JS detecta `file://` y apunta a `http://localhost:8000`.)

### 7. Probar búsquedas

Escribe consultas como:

- `perro`
- `gato negro`
- `un animal con rayas`
- `un mamífero acuático`
- `animales parecidos a un zorro`

Cada resultado muestra la imagen, el animal, el score de similitud
(1 − distancia coseno, en [0, 1]) y el nombre de archivo.

Comprobación rápida por terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "animal with stripes", "top_k": 5}'
```

## Errores comunes

| Síntoma | Causa probable / solución |
|---|---|
| `OPENROUTER_API_KEY no está definida` al arrancar | No existe `.env` o la clave está vacía. Copia `.env.example` y rellénala. |
| `OpenRouter devolvió HTTP 401` | Clave inválida o revocada. |
| `OpenRouter devolvió HTTP 402` | Sin créditos en la cuenta de OpenRouter. |
| `OpenRouter devolvió HTTP 404` | El slug del modelo no existe; revisa `GEMINI_EMBEDDING_MODEL` (p. ej. `google/gemini-embedding-2`). |
| `HTTP 429` | Límite de peticiones; espera y re-ejecuta la ingesta (es incremental). |
| Error 400 al embeber imágenes | Posible rechazo del data URI base64 (incertidumbre nº 1) o `USE_TASK_TYPES=true` no soportado (incertidumbre nº 3). Revisa `embeddings.py`. |
| Error al ingerir un `.webp` sin Pillow | Instala `pillow` (está en `requirements.txt`): el modelo solo admite PNG/JPEG y la conversión la hace Pillow. |
| "La colección está vacía" en logs de la API | No se ha ejecutado la ingesta, o `CHROMA_DB_PATH` apunta a otra carpeta. |
| Error de Chroma por dimensión de vectores | Cambiaste `EMBEDDING_DIMENSIONS` después de ingerir. Borra `chroma_db/` y re-ingiere. |
| Las imágenes salen como 404 en la web | `IMAGE_DATA_PATH` no apunta a la carpeta real o la imagen se movió tras la ingesta. |
| El frontend dice "No se pudo conectar con el backend" | FastAPI no está arrancado en el puerto 8000. |

## Extensiones previstas

- **Imagen → imagen:** `embeddings.embed_image_query()` ya existe; bastaría añadir
  un endpoint `POST /search-by-image` que reciba un fichero, lo embeba y reutilice
  `chroma_store.query_by_embedding()`. El frontend solo necesita un input de archivo.
- **Cambiar de modelo de embeddings:** edita `GEMINI_EMBEDDING_MODEL` en `.env`
  (cualquier modelo de embeddings de OpenRouter); borra `chroma_db/` y re-ingiere,
  porque los espacios vectoriales de modelos distintos no son comparables.
