"""PDF Search API — local semantic search over French PDF documents.

A small backend composed of two parts:

* an ingestion CLI that extracts, chunks, embeds and indexes PDF documents;
* a FastAPI application that serves similarity-search results over that index.
"""

__version__ = "0.1.0"
