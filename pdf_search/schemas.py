"""API request/response schemas.

Pydantic models define the public contract of the search service and give us
validation plus auto-generated OpenAPI docs for free.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .config import DEFAULT_TOP_K


class SearchRequest(BaseModel):
    """Body of a ``POST /search`` request."""

    query: str = Field(..., min_length=1, description="The user's search query.")
    top_k: int = Field(
        DEFAULT_TOP_K,
        ge=1,
        le=50,
        description="Maximum number of results to return.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "Quelle est la position du document sur les politiques publiques ?",
                "top_k": 5,
            }
        }
    }


class SearchResult(BaseModel):
    """A single ranked search hit with its provenance."""

    document_name: str = Field(..., description="Source PDF file name.")
    page_number: int = Field(..., description="1-based page the chunk came from.")
    chunk_index: int = Field(..., description="Global index of the chunk in the corpus.")
    score: float = Field(..., description="Cosine similarity in [-1, 1]; higher is better.")
    text: str = Field(..., description="The matching chunk's text content.")


class SearchResponse(BaseModel):
    """Body of a ``POST /search`` response."""

    query: str = Field(..., description="The query that was searched, echoed back.")
    results: list[SearchResult] = Field(
        default_factory=list, description="Ranked results, best first."
    )
