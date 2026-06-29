# Single image used for BOTH the ingestion CLI and the API server.
# The default command runs the API; ingestion is invoked as a one-off override
# (see README). The embedding model is baked in at build time so neither step
# pays a download cost at runtime.

FROM python:3.12-slim

# - PYTHONUNBUFFERED: stream logs immediately (no buffering) for `docker logs`.
# - HF_HOME: keep the model cache at a known, baked-in location.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Install the CPU-only PyTorch wheel explicitly. The default torch wheel bundles
# CUDA/NVIDIA libraries (multiple GB) that are useless for this CPU-only service,
# so we pull from PyTorch's CPU index first to keep the image small.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.2.2

# Install the remaining dependencies. torch is already satisfied above, so pip
# will not re-fetch the CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model weights into the image at build time. This makes the
# container fully self-contained and avoids a first-run download (the trade-off
# is a larger image).
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

# Application code.
COPY pdf_search ./pdf_search

# Persisted artefacts live here; mount a volume at /app/data to share the index
# between the ingestion step and the API server.
VOLUME ["/app/data"]

EXPOSE 8000

# Default: serve the API. Override the command to run ingestion, e.g.
#   docker run ... pdf-search python -m pdf_search.ingest /app/pdfs
CMD ["uvicorn", "pdf_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
