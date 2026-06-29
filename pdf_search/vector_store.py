"""Vector store: FAISS index + JSONL metadata sidecar.

The store persists two artefacts to disk so the API can load them after
ingestion:

* ``index.faiss``    — an inner-product FAISS index of normalized embeddings;
* ``metadata.jsonl`` — one JSON object per chunk, in the same row order as the
  index, holding document name, page number, chunk index and original text.

``IndexFlatIP`` performs an exact (brute-force) inner-product search. For the
small corpora targeted here that is the right trade-off: exact results, no
approximate-index tuning, and trivial to reason about. With normalized vectors
the inner product equals cosine similarity.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .chunker import Chunk
from .config import FAISS_INDEX_PATH, METADATA_PATH


class VectorStore:
    """Holds a FAISS index alongside aligned chunk metadata."""

    def __init__(self, index: faiss.Index, metadata: list[Chunk]) -> None:
        self.index = index
        self.metadata = metadata

    # --- construction -----------------------------------------------------

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: list[Chunk]) -> "VectorStore":
        """Build a store from embeddings and their aligned chunks.

        ``embeddings[i]`` must correspond to ``chunks[i]``.
        """
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"embeddings/chunks length mismatch: "
                f"{len(embeddings)} != {len(chunks)}"
            )
        if len(chunks) == 0:
            raise ValueError("Cannot build an index from zero chunks.")

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        return cls(index=index, metadata=list(chunks))

    # --- persistence ------------------------------------------------------

    def save(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        """Persist the FAISS index and metadata sidecar to disk."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))

        with metadata_path.open("w", encoding="utf-8") as fh:
            for chunk in self.metadata:
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    @classmethod
    def load(
        cls,
        index_path: Path = FAISS_INDEX_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> "VectorStore":
        """Load a previously persisted store from disk."""
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Index or metadata not found. Run the ingestion program first "
                f"(looked for {index_path} and {metadata_path})."
            )

        index = faiss.read_index(str(index_path))
        metadata: list[Chunk] = []
        with metadata_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    metadata.append(Chunk(**json.loads(line)))
        return cls(index=index, metadata=metadata)

    # --- query ------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, top_k: int
    ) -> list[tuple[Chunk, float]]:
        """Return up to ``top_k`` ``(chunk, score)`` pairs, best first.

        ``query_embedding`` is expected to be a single normalized vector. The
        score is cosine similarity in ``[-1, 1]``.
        """
        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS pads with -1 when fewer than k results exist
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def __len__(self) -> int:
        return self.index.ntotal
