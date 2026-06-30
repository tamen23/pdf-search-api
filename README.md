# PDF Search API

A small backend that lets analysts run **semantic search over a local collection
of French PDF documents** (parliamentary proceedings, public hearings, official
reports, …). It has two parts:

1. **An ingestion CLI** — extracts text from PDFs, splits it into chunks, embeds
   each chunk with a local CPU model, and persists a [FAISS](https://github.com/facebookresearch/faiss)
   index plus chunk metadata to disk.
2. **A FastAPI server** — loads that index and exposes `POST /search`, returning
   the most relevant chunks with their provenance (document, page, chunk index,
   similarity score, text).

Everything runs locally on CPU. No paid APIs.

---

## Architecture

```
PDFs ──► extract (PyMuPDF) ──► chunk (sentence-based) ──► embed (MiniLM) ──► FAISS index + metadata.jsonl
                                                                                        │
                                                       query ──► embed ──► FAISS search ◄┘ ──► ranked results
```

The code is organised as a small, layered Python package. The two entry points
(`ingest`, `api`) are **thin orchestrators**; all reusable logic lives in
importable, testable core modules that never depend on FastAPI or argparse.

```
pdf_search/
├── config.py          # all tunables, env-overridable
├── pdf_extractor.py   # PDF -> pages (page-aware, PyMuPDF)
├── chunker.py         # page text -> overlapping sentence-based chunks
├── embedder.py        # sentence-transformers wrapper (lazy, normalized output)
├── vector_store.py    # FAISS IndexFlatIP + JSONL metadata: build/save/load/search
├── ingest.py          # CLI entry point  (python -m pdf_search.ingest <folder>)
├── schemas.py         # Pydantic request/response models
└── api.py             # FastAPI app: POST /search, GET /health
```

### Key technical choices

| Concern        | Choice                                              | Why |
|----------------|-----------------------------------------------------|-----|
| PDF extraction | **PyMuPDF**, page by page                           | Fast, accurate French extraction; keeps page numbers for provenance. |
| Chunking       | **Sentence-based**, ~5 sentences with 1 overlap     | Linguistically coherent chunks; overlap preserves cross-boundary context. |
| Embeddings     | **`paraphrase-multilingual-MiniLM-L12-v2`**         | Multilingual (French), small, CPU-friendly, as suggested by the brief. |
| Similarity     | **Cosine** via normalized vectors + `IndexFlatIP`   | Scores land in an intuitive `[-1, 1]` range; exact search. |
| Vector index   | **FAISS `IndexFlatIP`** (exact, brute-force)        | Corpus is small → exact search beats tuning an approximate index. |
| Metadata       | **JSONL sidecar**, one row per chunk, aligned to FAISS | Transparent, inspectable, no database needed at this scale. |
| API            | **FastAPI + Pydantic**                              | Typed schemas + automatic OpenAPI docs at `/docs`. |

---

## Quick start (Docker Compose — recommended)

Prerequisites: Docker installed and running. The embedding model is baked into
the image at build time, so there is **no model download at runtime**.

`docker-compose.yml` defines two services — `ingest` (a one-off job) and `api`
(the long-running server) — sharing the same `data/` volume, so the index built
by `ingest` is read by `api`.

### 1. Build the image

```bash
docker compose build
```

### 2. Place the PDF files locally

Download the PDFs from the provided source and drop them into a local `./PDFs`
folder in the project root.

### 3. Run the ingestion (build the index)

```bash
docker compose run --rm ingest
```

This extracts, chunks, embeds and indexes the PDFs. It exits when done, printing
`Done: N vector(s) indexed.`

### 4. Verify the index and metadata were created

```bash
ls -la data/index
# Expected:
#   index.faiss        (the FAISS vector index)
#   metadata.jsonl     (one JSON object per chunk)

head -n 1 data/index/metadata.jsonl   # inspect one chunk's metadata
```

### 5. Start the API server

```bash
docker compose up api
```

Wait for `API ready: N chunk(s) indexed.`, then in another terminal check it is up:
`curl http://localhost:8000/health` → `{"status":"ok","indexed_chunks":N}`.
Interactive API docs are at <http://localhost:8000/docs>. Stop the server with `Ctrl+C`.

### 6. Call the search endpoint

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Quelle est la position du document sur les politiques publiques ?", "top_k": 5}'
```

Example response:

```json
{
  "query": "Quelle est la position du document sur les politiques publiques ?",
  "results": [
    {
      "document_name": "example.pdf",
      "page_number": 3,
      "chunk_index": 12,
      "score": 0.82,
      "text": "Contenu du passage correspondant..."
    }
  ]
}
```

### 7. Rebuild the index if the PDF folder changes

Re-run step 3 (`docker compose run --rm ingest`) — it overwrites `data/index/`.
Restart the API (step 5) to load the new index.

---

### Alternative: plain `docker run` (without Compose)

The same flow without Compose, showing the volume mounts explicitly:

```bash
# Build
docker build -t pdf-search:latest .

# Ingest (mount the PDFs read-only and the data/ output folder)
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/PDFs:/app/pdfs:ro" \
  pdf-search:latest \
  python -m pdf_search.ingest /app/pdfs

# Serve
docker run --rm \
  -p 8000:8000 \
  -v "$(pwd)/data:/app/data" \
  pdf-search:latest
```

> On Windows Git Bash, prefix the `docker run` commands with `MSYS_NO_PATHCONV=1`
> so the `/app/...` container paths are not rewritten.

---

## Running locally without Docker

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pdf_search.ingest ./PDFs                  # ingest (downloads the model on first run)
uvicorn pdf_search.api:app --reload                 # serve
```

Configuration (model name, chunk size, paths, default `top_k`) can be overridden
via environment variables — see `pdf_search/config.py` and `.env.example`.

---

## Beyond the brief

A few extras were added deliberately to reflect how the project would be built in
practice. They are intentionally proportionate — no premature scaling or
gold-plating — and each maps to a quality signal:

- **Evaluation harness** (`python -m pdf_search.evaluate`) — a small labelled set
  of `(query → expected document)` pairs scored with **recall@k** and **MRR**.
  Retrieval quality is something to *measure*, not assume; this also acts as a
  regression check when chunking or the model changes. (On the sample corpus it
  honestly reports ~0.6 recall@5 — the misses come from corpus imbalance, where
  one 128-chunk document crowds out tiny 2–4 chunk documents. Exactly the kind of
  issue an eval harness exists to surface.)
- **Structured JSON logging + request middleware** — every request gets an
  `X-Request-ID` (echoed in the response header) and is logged as a JSON line with
  method, path, status and `duration_ms`. These logs are ready for a log
  aggregator in a real deployment.
- **Tests** — fast, deterministic unit tests (chunker, vector store) plus API
  integration tests against the `/search` contract, all without loading the model.
  Run with `pytest` or `make test`.
- **Linting & formatting** — `ruff` config in `pyproject.toml`, enforced in CI.
- **CI** — GitHub Actions runs lint + format check + tests on every push/PR.
- **Makefile** — `make build | ingest | serve | test | lint | eval` wrap the
  common workflows.
- **`.env.example`** — documents the overridable configuration.

---

## Solution review

### Main limitations

- **Exact, in-memory search only.** `IndexFlatIP` is brute-force and the whole
  index lives in RAM. Perfect for a few documents; it would not scale to millions
  of chunks without switching to an approximate index (IVF/HNSW) or a dedicated
  vector database.
- **No OCR.** Text is read from the PDF text layer. Scanned, image-only PDFs
  yield no text and are silently skipped (one of the provided documents,
  `AFF-…-ACCORD.pdf`, is exactly this case).
- **Minimal text cleaning.** Headers, footers, page numbers and other artefacts
  are kept (the brief explicitly de-prioritises cleaning). They add some noise to
  embeddings.
- **Naive sentence splitting.** A regex heuristic, not a real sentence tokenizer;
  it can mis-split on abbreviations or unusual punctuation.
- **Single-process, no auth, no rate limiting.** This is a take-home, not a
  hardened service.

### When search quality may be poor

- **Image-only / scanned documents** (no text layer) → no results from them.
- **Very short or keyword-only queries** — dense retrieval favours semantic
  phrasing; a pure lexical match (a code, a reference number) may rank poorly.
- **Tables and heavily formatted layouts**, where PDF extraction interleaves
  columns or breaks rows, producing garbled chunks.
- **Cross-chunk answers** — if the relevant information spans more text than one
  chunk holds, retrieval may surface only part of it.

### Assumptions made

- PDFs are already downloaded locally; the ingestion folder path is passed as a
  CLI argument.
- Documents are primarily French → a multilingual embedding model.
- The corpus is small (a handful of documents) → exact FAISS search and an
  in-memory index are appropriate.
- One global, rebuilt-from-scratch index per ingestion run (no incremental
  updates) is acceptable at this scale.

### What I would improve with more time

- **Hybrid retrieval** (BM25/keyword + dense) to fix the keyword/reference-number
  weakness.
- **Light, targeted cleaning** — strip repeated headers/footers detected across
  pages.
- **Better chunking** — token-aware sizing matched to the model's context, or
  layout-aware splitting; optionally an OCR fallback (Tesseract) for scanned PDFs.
- **Tests + CI + structured logging** as first-class (a basic test suite is
  included; see `tests/`).
- **Result re-ranking** with a cross-encoder for higher precision on the top-k.

### Toward a production-ready version

- **Persistent vector database** (Qdrant, Weaviate, pgvector, or FAISS-on-disk
  with IVF/HNSW) for scale and incremental updates.
- **Decoupled ingestion pipeline** — a queue/worker model so documents can be
  ingested asynchronously and incrementally, with idempotent re-processing.
- **Observability** — structured logs, metrics, tracing; health/readiness wired
  to an orchestrator.
- **API hardening** — auth, rate limiting, input limits, pagination.
- **Model serving** — share one embedding model across workers; consider a
  GPU/batched embedding service for large ingestion volumes.
- **Evaluation harness** — a labelled query set to measure retrieval quality and
  catch regressions when models or chunking change.

---

## Notes

- `data/` (the generated index) and `PDFs/` (source documents) are git-ignored;
  the index is reproduced by running ingestion.
- The embedding model is downloaded automatically on first local run, or baked
  into the Docker image at build time.
