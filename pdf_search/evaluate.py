"""Retrieval evaluation harness.

Runs a small labelled set of (query -> expected document) pairs against the
persisted index and reports **recall@k** and **MRR** (mean reciprocal rank).

The point is not a rigorous benchmark — the labelled set is tiny and
hand-built — but to demonstrate that retrieval quality is something we *measure*,
not just assume. It also doubles as a regression check: if a change to chunking
or the embedding model hurts retrieval, these numbers move.

Run it after ingestion:

    python -m pdf_search.evaluate            # default k=5
    python -m pdf_search.evaluate --k 3
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .embedder import Embedder
from .vector_store import VectorStore

logger = logging.getLogger("pdf_search.evaluate")

QUERIES_PATH = Path(__file__).with_name("eval_queries.json")


def load_queries(path: Path = QUERIES_PATH) -> list[dict[str, str]]:
    """Load the labelled (query, expected_document) pairs."""
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def evaluate(k: int = 5) -> dict[str, float]:
    """Compute recall@k and MRR for the labelled query set.

    * recall@k: fraction of queries whose expected document appears in the
      top-k retrieved chunks.
    * MRR: mean of 1/rank of the first hit on the expected document (0 if absent).
    """
    store = VectorStore.load()
    embedder = Embedder()
    queries = load_queries()

    hits = 0
    reciprocal_ranks = 0.0

    for item in queries:
        query = item["query"]
        expected = item["expected_document"]

        query_embedding = embedder.encode([query])[0]
        results = store.search(query_embedding, top_k=k)
        retrieved_docs = [chunk.document_name for chunk, _ in results]

        rank = next(
            (i + 1 for i, doc in enumerate(retrieved_docs) if doc == expected),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks += 1.0 / rank

        status = f"rank {rank}" if rank is not None else "MISS"
        logger.info("%-55s -> %s", query[:55], status)

    n = len(queries)
    metrics = {
        "queries": float(n),
        f"recall@{k}": hits / n if n else 0.0,
        "mrr": reciprocal_ranks / n if n else 0.0,
    }
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pdf_search.evaluate",
        description="Evaluate retrieval quality (recall@k, MRR) on a labelled set.",
    )
    parser.add_argument("--k", type=int, default=5, help="Cut-off for recall@k.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    metrics = evaluate(k=args.k)
    logger.info("-" * 40)
    for name, value in metrics.items():
        logger.info("%-12s %.3f", name, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
