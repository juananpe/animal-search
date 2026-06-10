"""API FastAPI: búsqueda semántica texto → imagen.

Arranque:
    uvicorn backend.main:app --reload --port 8000

Endpoints:
    GET  /health                  estado básico + nº de imágenes indexadas
    POST /search                  búsqueda semántica por texto
    GET  /images/{path}           sirve imágenes locales (con protección
                                  contra path traversal)
    GET  /                        sirve el frontend estático
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import chroma_store, config, embeddings
from .schemas import HealthResponse, SearchRequest, SearchResponse, SearchResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
logger = logging.getLogger("api")

app = FastAPI(title="Animal Semantic Search", version="0.1.0")

# CORS abierto para desarrollo local (permite abrir el frontend como
# archivo o desde otro puerto). Restringir en cualquier despliegue real.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

FRONTEND_DIR = config.PROJECT_ROOT / "frontend"


@app.on_event("startup")
def startup() -> None:
    config.validate_config()
    logger.info("Imágenes indexadas en Chroma: %d", chroma_store.count())
    if chroma_store.count() == 0:
        logger.warning("La colección está vacía: ejecuta `python backend/ingest.py`.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", indexed_images=chroma_store.count())


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    try:
        query_vector = embeddings.embed_text(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except embeddings.EmbeddingError as exc:
        logger.error("Fallo generando embedding de la consulta: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="No se pudo generar el embedding de la consulta (OpenRouter).",
        ) from exc

    hits = chroma_store.query_by_embedding(query_vector, request.top_k)

    results = [
        SearchResult(
            image_url=f"/images/{hit['metadata'].get('relative_path', '')}",
            animal=str(hit["metadata"].get("animal", "unknown")),
            score=hit["score"],
            filename=str(hit["metadata"].get("filename", "")),
            relative_path=str(hit["metadata"].get("relative_path", "")),
        )
        for hit in hits
    ]
    logger.info('Búsqueda "%s" (top_k=%d) -> %d resultados', request.query, request.top_k, len(results))
    return SearchResponse(results=results)


@app.get("/images/{image_path:path}")
def serve_image(image_path: str) -> FileResponse:
    """Sirve una imagen de data/images/ con protección contra path traversal."""
    base = config.IMAGE_DATA_PATH.resolve()
    candidate = (base / image_path).resolve()

    # La ruta resuelta DEBE quedar dentro de la carpeta base. Esto bloquea
    # "../", rutas absolutas y symlinks que apunten fuera.
    if not candidate.is_relative_to(base):
        raise HTTPException(status_code=403, detail="Ruta no permitida.")
    if not candidate.is_file() or candidate.suffix.lower() not in config.VALID_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Imagen no encontrada.")

    return FileResponse(candidate)


# El frontend estático se monta al final para no capturar /health, /search...
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
