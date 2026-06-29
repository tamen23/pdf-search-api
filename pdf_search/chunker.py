"""Text chunking.

Splits page text into overlapping, sentence-based chunks. Sentence boundaries
keep chunks linguistically coherent (better for embedding quality than blind
fixed-size cuts), and a small overlap preserves context that straddles a
boundary.

Chunking is done per page so each resulting chunk inherits the page number from
its source page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP_SENTENCES, CHUNK_SIZE_SENTENCES
from .pdf_extractor import Page

# Lightweight sentence splitter: break after ., !, ? or newline runs. This is a
# pragmatic heuristic, not a full NLP sentence tokenizer — adequate for chunking
# and avoids pulling in a heavy dependency for marginal gain.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    """A unit of indexed text with its provenance.

    Attributes:
        document_name: Source PDF file name.
        page_number: 1-based page the chunk came from.
        chunk_index: Global, 0-based index of the chunk across the whole corpus.
        text: The chunk's text content.
    """

    document_name: str
    page_number: int
    chunk_index: int
    text: str


def _split_sentences(text: str) -> list[str]:
    """Split text into trimmed, non-empty sentences."""
    parts = _SENTENCE_BOUNDARY.split(text)
    return [s.strip() for s in parts if s and s.strip()]


def _group_sentences(
    sentences: list[str],
    size: int,
    overlap: int,
) -> list[str]:
    """Group sentences into overlapping windows joined back into chunk text."""
    if not sentences:
        return []

    step = max(1, size - overlap)
    chunks: list[str] = []
    for start in range(0, len(sentences), step):
        window = sentences[start : start + size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + size >= len(sentences):
            break
    return chunks


def chunk_pages(
    pages: list[Page],
    *,
    size: int = CHUNK_SIZE_SENTENCES,
    overlap: int = CHUNK_OVERLAP_SENTENCES,
) -> list[Chunk]:
    """Turn extracted pages into a flat, globally-indexed list of chunks.

    The ``chunk_index`` is assigned sequentially across the entire corpus so it
    uniquely identifies a chunk and aligns 1:1 with its row in the vector index.
    """
    chunks: list[Chunk] = []
    next_index = 0
    for page in pages:
        sentences = _split_sentences(page.text)
        for chunk_text in _group_sentences(sentences, size, overlap):
            chunks.append(
                Chunk(
                    document_name=page.document_name,
                    page_number=page.page_number,
                    chunk_index=next_index,
                    text=chunk_text,
                )
            )
            next_index += 1
    return chunks
