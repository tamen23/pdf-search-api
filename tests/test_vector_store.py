"""Unit tests for the FAISS-backed vector store.

These avoid loading the embedding model: we feed in small, hand-made normalized
vectors so the tests are fast and deterministic.
"""

from __future__ import annotations

import numpy as np
import pytest

from pdf_search.chunker import Chunk
from pdf_search.vector_store import VectorStore


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(document_name="doc.pdf", page_number=i + 1, chunk_index=i, text=f"chunk {i}")
        for i in range(n)
    ]


def _unit_vectors() -> np.ndarray:
    # Three orthonormal 3-D vectors so cosine similarity is easy to reason about.
    return np.eye(3, dtype=np.float32)


def test_build_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        VectorStore.build(_unit_vectors(), _chunks(2))


def test_build_rejects_empty() -> None:
    with pytest.raises(ValueError):
        VectorStore.build(np.empty((0, 3), dtype=np.float32), [])


def test_search_returns_best_match_first() -> None:
    store = VectorStore.build(_unit_vectors(), _chunks(3))

    # Query identical to the second vector -> that chunk should rank first
    # with cosine similarity ~1.0.
    query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=3)

    assert results[0][0].chunk_index == 1
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)


def test_search_top_k_is_capped_to_index_size() -> None:
    store = VectorStore.build(_unit_vectors(), _chunks(3))
    results = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=10)
    assert len(results) == 3


def test_save_and_load_roundtrip(tmp_path) -> None:
    store = VectorStore.build(_unit_vectors(), _chunks(3))
    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.jsonl"
    store.save(index_path, metadata_path)

    loaded = VectorStore.load(index_path, metadata_path)

    assert len(loaded) == 3
    assert [c.text for c in loaded.metadata] == ["chunk 0", "chunk 1", "chunk 2"]

    # A query still resolves to the right chunk after reloading from disk.
    results = loaded.search(np.array([0.0, 0.0, 1.0], dtype=np.float32), top_k=1)
    assert results[0][0].chunk_index == 2


def test_load_missing_files_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nope.faiss", tmp_path / "nope.jsonl")
