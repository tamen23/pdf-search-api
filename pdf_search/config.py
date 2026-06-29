"""Central configuration for the PDF Search API.

All tunables live here in one place and can be overridden via environment
variables (12-factor friendly), so the same code runs identically on a laptop
and inside a container without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Storage layout -------------------------------------------------------

# Root folder where generated artefacts are persisted. Mounted as a Docker
# volume so the index survives between the ingestion step and the API server.
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

# Sub-folder holding the vector index + metadata produced by ingestion.
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(DATA_DIR / "index")))

# Individual artefact paths.
FAISS_INDEX_PATH = INDEX_DIR / "index.faiss"
METADATA_PATH = INDEX_DIR / "metadata.jsonl"

# --- Embedding model ------------------------------------------------------

# Multilingual, French-capable, CPU-runnable sentence-transformers model.
MODEL_NAME = os.getenv(
    "MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- Chunking parameters --------------------------------------------------

# Sentence-based chunking: group roughly this many sentences per chunk, with a
# small overlap so context that straddles a boundary is not lost.
CHUNK_SIZE_SENTENCES = int(os.getenv("CHUNK_SIZE_SENTENCES", "5"))
CHUNK_OVERLAP_SENTENCES = int(os.getenv("CHUNK_OVERLAP_SENTENCES", "1"))

# --- Search ---------------------------------------------------------------

# Default number of results returned by the search endpoint when the client
# does not specify one.
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
