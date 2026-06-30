"""Ingestion CLI.

Thin orchestrator that turns a folder of PDFs into a persisted vector index:

    PDFs -> extract pages -> chunk -> embed -> FAISS index + metadata

Run as a module:

    python -m pdf_search.ingest /path/to/pdfs

The input folder path is a required command-line argument, per the brief.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .chunker import chunk_pages
from .config import FAISS_INDEX_PATH, METADATA_PATH
from .embedder import Embedder
from .pdf_extractor import extract_pages, iter_pdf_paths
from .vector_store import VectorStore

logger = logging.getLogger("pdf_search.ingest")


def run_ingestion(pdf_folder: Path) -> VectorStore:
    """Run the full ingestion pipeline and persist the resulting store."""
    pdf_paths = iter_pdf_paths(pdf_folder)
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {pdf_folder}")

    logger.info("Found %d PDF file(s) in %s", len(pdf_paths), pdf_folder)

    # 1. Extract + 2. chunk, document by document.
    all_chunks = []
    indexed_docs = 0
    skipped_docs = 0
    for pdf_path in pdf_paths:
        pages = extract_pages(pdf_path)
        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)

        if chunks:
            indexed_docs += 1
            logger.info(
                "%-45s %3d page(s) -> %4d chunk(s)",
                pdf_path.name,
                len(pages),
                len(chunks),
            )
        else:
            # No extractable text: most often an image-only / scanned PDF with
            # no text layer. We skip it (rather than fail the whole run) and warn
            # loudly so the operator can tell exactly which document was dropped.
            skipped_docs += 1
            logger.warning(
                "%-45s no extractable text (scanned/image PDF? OCR needed) -> SKIPPED",
                pdf_path.name,
            )

    if not all_chunks:
        raise SystemExit("No extractable text found in the provided PDFs.")

    # 3. Embed.
    logger.info("Embedding %d chunk(s)... (loads the model on first run)", len(all_chunks))
    embedder = Embedder()
    embeddings = embedder.encode([c.text for c in all_chunks])

    # 4. Build + persist the index.
    store = VectorStore.build(embeddings, all_chunks)
    store.save()

    logger.info("Index written to %s", FAISS_INDEX_PATH)
    logger.info("Metadata written to %s", METADATA_PATH)
    logger.info(
        "Done: %d vector(s) indexed from %d/%d document(s)%s.",
        len(store),
        indexed_docs,
        len(pdf_paths),
        f" ({skipped_docs} skipped)" if skipped_docs else "",
    )
    return store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pdf_search.ingest",
        description="Ingest a folder of PDF documents into a local FAISS index.",
    )
    parser.add_argument(
        "pdf_folder",
        type=Path,
        help="Path to the local folder containing the PDF documents to ingest.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    run_ingestion(args.pdf_folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
