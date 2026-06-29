"""FastAPI application serving similarity search over the indexed chunks.

The app is a thin delivery layer: on startup it loads the persisted FAISS index
and the embedding model once, then the ``/search`` handler simply embeds the
query and delegates ranking to the :class:`VectorStore`.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from .embedder import Embedder
from .logging_config import configure_logging
from .schemas import SearchRequest, SearchResponse, SearchResult
from .vector_store import VectorStore

logger = logging.getLogger("pdf_search.api")

# Shared state populated at startup. Loading the index and model once (rather
# than per-request) keeps search latency low.
state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the index and embedding model on startup; release on shutdown."""
    configure_logging()
    try:
        store = VectorStore.load()
    except FileNotFoundError as exc:
        # Fail loudly: the API is useless without an index, and a clear message
        # points the operator at the ingestion step.
        logger.error("%s", exc)
        raise

    embedder = Embedder()
    embedder.warm_up()  # force model load now so the first request is not slow
    state["store"] = store
    state["embedder"] = embedder
    logger.info("API ready: %d chunk(s) indexed.", len(store))

    yield

    state.clear()


app = FastAPI(
    title="PDF Search API",
    description="Semantic search over a local collection of French PDF documents.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id, time the request, and log it as structured JSON.

    The request id is echoed back in the ``X-Request-ID`` header so a client can
    correlate its call with the server-side log line.
    """
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex)
    start = time.perf_counter()

    response = await call_next(request)

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness/readiness probe reporting whether the index is loaded."""
    store = state.get("store")
    return {
        "status": "ok" if store is not None else "no_index",
        "indexed_chunks": len(store) if store is not None else 0,
    }


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    """Embed the query and return the most similar indexed chunks."""
    store: VectorStore | None = state.get("store")  # type: ignore[assignment]
    embedder: Embedder | None = state.get("embedder")  # type: ignore[assignment]
    if store is None or embedder is None:
        raise HTTPException(status_code=503, detail="Index not loaded.")

    query_embedding = embedder.encode([request.query])[0]
    hits = store.search(query_embedding, top_k=request.top_k)

    results = [
        SearchResult(
            document_name=chunk.document_name,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            score=score,
            text=chunk.text,
        )
        for chunk, score in hits
    ]
    return SearchResponse(query=request.query, results=results)
