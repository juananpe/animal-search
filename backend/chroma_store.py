"""Capa de acceso a ChromaDB (persistente en disco).

Encapsula: creación/recuperación de la colección, inserción de embeddings,
consulta por vector y detección de duplicados. El resto del código no debe
importar chromadb directamente.
"""

import logging
from typing import Any

import chromadb

from . import config

logger = logging.getLogger(__name__)

_client: chromadb.api.ClientAPI | None = None


def _get_client() -> chromadb.api.ClientAPI:
    global _client
    if _client is None:
        config.CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DB_PATH))
    return _client


def get_collection() -> chromadb.Collection:
    """Crea o recupera la colección configurada, con distancia coseno."""
    return _get_client().get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def exists(doc_id: str) -> bool:
    """True si ya hay un documento con ese id (evita duplicados en la ingesta)."""
    result = get_collection().get(ids=[doc_id], include=[])
    return len(result["ids"]) > 0


def add_image(doc_id: str, embedding: list[float], metadata: dict[str, Any]) -> None:
    """Inserta (o reemplaza) el embedding de una imagen con sus metadatos.

    upsert hace la ingesta idempotente: re-ejecutarla no crea duplicados.
    """
    get_collection().upsert(ids=[doc_id], embeddings=[embedding], metadatas=[metadata])


def query_by_embedding(embedding: list[float], top_k: int) -> list[dict[str, Any]]:
    """Devuelve los top_k vecinos más cercanos al vector dado.

    Cada resultado incluye los metadatos y un "score" de similitud en [0, 1]
    derivado de la distancia coseno de Chroma (score = 1 - distancia).
    """
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    result = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, count),
        include=["metadatas", "distances"],
    )

    hits: list[dict[str, Any]] = []
    for doc_id, metadata, distance in zip(
        result["ids"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            {
                "id": doc_id,
                "metadata": metadata or {},
                "score": round(1.0 - float(distance), 4),
            }
        )
    return hits


def count() -> int:
    """Número de imágenes indexadas."""
    return get_collection().count()
