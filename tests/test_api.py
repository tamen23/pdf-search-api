"""Integration test for the /search API contract.

We exercise the real FastAPI route and response schema, but inject a tiny
hand-built index and a stub embedder so the test runs in milliseconds without
loading the 470MB embedding model.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pdf_search import api
from pdf_search.chunker import Chunk
from pdf_search.vector_store import VectorStore


class StubEmbedder:
    """Maps a fixed set of queries to known unit vectors; no model involved."""

    def encode(self, texts: list[str]) -> np.ndarray:
        # One 3-D unit vector per query. "alpha" aligns with the first indexed
        # chunk, "gamma" with the third.
        table = {
            "alpha": [1.0, 0.0, 0.0],
            "gamma": [0.0, 0.0, 1.0],
        }
        return np.array(
            [table.get(t, [0.0, 0.0, 0.0]) for t in texts], dtype=np.float32
        )


@pytest.fixture
def client():
    """A TestClient with the app state pre-populated (lifespan bypassed).

    Instantiating ``TestClient(app)`` *without* using it as a context manager
    does not run the lifespan handler, so the real embedding model is never
    loaded. We populate ``api.state`` directly with a stub instead.
    """
    chunks = [
        Chunk(document_name="a.pdf", page_number=1, chunk_index=0, text="alpha text"),
        Chunk(document_name="b.pdf", page_number=2, chunk_index=1, text="beta text"),
        Chunk(document_name="c.pdf", page_number=3, chunk_index=2, text="gamma text"),
    ]
    store = VectorStore.build(np.eye(3, dtype=np.float32), chunks)

    api.state["store"] = store
    api.state["embedder"] = StubEmbedder()
    yield TestClient(api.app)
    api.state.clear()


def test_search_returns_expected_contract(client):
    resp = client.post("/search", json={"query": "alpha", "top_k": 2})
    assert resp.status_code == 200

    body = resp.json()
    assert body["query"] == "alpha"
    assert len(body["results"]) == 2

    top = body["results"][0]
    # Every required field from the brief must be present.
    assert set(top) == {"document_name", "page_number", "chunk_index", "score", "text"}
    # "alpha" query aligns with the first chunk.
    assert top["document_name"] == "a.pdf"
    assert top["chunk_index"] == 0
    assert top["score"] == pytest.approx(1.0, abs=1e-5)


def test_search_respects_top_k(client):
    resp = client.post("/search", json={"query": "gamma", "top_k": 1})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 1
    assert body["results"][0]["document_name"] == "c.pdf"


def test_search_rejects_empty_query(client):
    # min_length=1 on the schema -> 422 validation error.
    resp = client.post("/search", json={"query": "", "top_k": 5})
    assert resp.status_code == 422


def test_response_has_request_id_header(client):
    resp = client.post("/search", json={"query": "alpha", "top_k": 1})
    assert "x-request-id" in {k.lower() for k in resp.headers}
