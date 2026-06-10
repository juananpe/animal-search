"""Script de ingesta: indexa las imágenes de data/images/ en ChromaDB.

Uso:
    python backend/ingest.py            # ingesta incremental (salta duplicados)
    python backend/ingest.py --force    # re-embebe todo (upsert)

Recorre data/images/ recursivamente; el nombre de la primera subcarpeta
se usa como metadato "animal". El id estable de cada documento es su
ruta relativa, de modo que re-ejecutar la ingesta no crea duplicados.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Permite ejecutar tanto `python backend/ingest.py` como `python -m backend.ingest`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import chroma_store, config, embeddings  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def find_images(root: Path) -> list[Path]:
    """Imágenes válidas bajo root, ordenadas para logs reproducibles."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in config.VALID_IMAGE_EXTENSIONS
    )


def build_metadata(image_path: Path, root: Path) -> dict[str, str]:
    relative = image_path.relative_to(root)
    # La primera carpeta es la categoría; si la imagen está suelta, "unknown".
    animal = relative.parts[0] if len(relative.parts) > 1 else "unknown"
    return {
        "animal": animal,
        "filename": image_path.name,
        "relative_path": relative.as_posix(),
        "source": "local_seed_folder",
    }


def ingest(force: bool = False) -> None:
    config.validate_config()
    root = config.IMAGE_DATA_PATH

    if not root.is_dir():
        logger.error("No existe la carpeta de imágenes: %s", root)
        logger.error("Crea data/images/ con subcarpetas por animal y vuelve a ejecutar.")
        sys.exit(1)

    images = find_images(root)
    if not images:
        logger.warning("No se encontraron imágenes en %s", root)
        sys.exit(0)

    logger.info("Modelo de embeddings: %s", config.GEMINI_EMBEDDING_MODEL)
    logger.info("Colección Chroma:     %s (%s)", config.CHROMA_COLLECTION_NAME, config.CHROMA_DB_PATH)
    logger.info("Imágenes encontradas: %d", len(images))

    added, skipped, failed = 0, 0, 0
    start = time.time()

    for i, image_path in enumerate(images, start=1):
        metadata = build_metadata(image_path, root)
        doc_id = metadata["relative_path"]  # id estable -> sin duplicados
        prefix = f"[{i}/{len(images)}] {doc_id}"

        if not force and chroma_store.exists(doc_id):
            skipped += 1
            logger.info("%s — ya indexada, se omite", prefix)
            continue

        try:
            vector = embeddings.embed_image(image_path)
            chroma_store.add_image(doc_id, vector, metadata)
            added += 1
            logger.info("%s — OK (animal=%s, dims=%d)", prefix, metadata["animal"], len(vector))
        except (embeddings.EmbeddingError, OSError) as exc:
            failed += 1
            logger.error("%s — FALLO: %s", prefix, exc)

    elapsed = time.time() - start
    logger.info("-" * 60)
    logger.info(
        "Ingesta terminada en %.1fs — añadidas: %d, omitidas: %d, fallidas: %d, total en BD: %d",
        elapsed, added, skipped, failed, chroma_store.count(),
    )
    if failed:
        logger.warning("Hubo fallos: revisa los errores anteriores y re-ejecuta (es incremental).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingesta de imágenes en ChromaDB")
    parser.add_argument("--force", action="store_true", help="Re-embebe imágenes ya indexadas")
    args = parser.parse_args()
    ingest(force=args.force)
