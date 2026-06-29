# Convenience wrapper around the common workflows. Override variables on the
# command line, e.g.  make ingest PDFS=./my-pdfs
#
# Docker targets assume Docker is installed and running.

IMAGE ?= pdf-search:latest
PDFS  ?= ./PDFs
DATA  ?= $(CURDIR)/data
PORT  ?= 8000

.PHONY: help build ingest serve rebuild test lint format eval clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

# --- Docker workflow ------------------------------------------------------

build:  ## Build the Docker image (bakes in the embedding model)
	docker build -t $(IMAGE) .

ingest:  ## Ingest PDFs from $(PDFS) into the index (in Docker)
	docker run --rm \
		-v "$(DATA):/app/data" \
		-v "$(CURDIR)/$(notdir $(PDFS)):/app/pdfs:ro" \
		$(IMAGE) python -m pdf_search.ingest /app/pdfs

serve:  ## Run the API server on $(PORT) (in Docker)
	docker run --rm -p $(PORT):8000 -v "$(DATA):/app/data" $(IMAGE)

rebuild: ingest  ## Alias: re-run ingestion to rebuild the index

# --- Local dev ------------------------------------------------------------

test:  ## Run the unit/integration tests
	pytest -q

lint:  ## Lint with ruff
	ruff check .

format:  ## Auto-format with ruff
	ruff format .

eval:  ## Run the retrieval evaluation harness against the local index
	python -m pdf_search.evaluate

clean:  ## Remove the generated index
	rm -f data/index/index.faiss data/index/metadata.jsonl
