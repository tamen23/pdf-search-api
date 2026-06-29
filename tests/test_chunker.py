"""Unit tests for the sentence-based chunker."""

from __future__ import annotations

from pdf_search.chunker import chunk_pages
from pdf_search.pdf_extractor import Page


def _page(text: str, *, doc: str = "doc.pdf", page: int = 1) -> Page:
    return Page(document_name=doc, page_number=page, text=text)


def test_chunks_carry_page_provenance() -> None:
    pages = [_page("Phrase une. Phrase deux.", page=3)]
    chunks = chunk_pages(pages, size=1, overlap=0)

    assert chunks, "expected at least one chunk"
    assert all(c.document_name == "doc.pdf" for c in chunks)
    assert all(c.page_number == 3 for c in chunks)


def test_chunk_index_is_global_and_sequential() -> None:
    pages = [
        _page("A. B. C.", page=1),
        _page("D. E. F.", page=2),
    ]
    chunks = chunk_pages(pages, size=1, overlap=0)

    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_overlap_repeats_boundary_sentence() -> None:
    pages = [_page("S1. S2. S3. S4.", page=1)]
    chunks = chunk_pages(pages, size=2, overlap=1)

    # With size=2/overlap=1 the windows are (S1,S2), (S2,S3), (S3,S4):
    # the last sentence of each chunk reappears as the first of the next.
    assert len(chunks) == 3
    assert "S2" in chunks[0].text and "S2" in chunks[1].text


def test_empty_page_yields_no_chunks() -> None:
    assert chunk_pages([_page("   ", page=1)]) == []
    assert chunk_pages([]) == []


def test_size_one_no_overlap_one_chunk_per_sentence() -> None:
    pages = [_page("Un. Deux. Trois.", page=1)]
    chunks = chunk_pages(pages, size=1, overlap=0)
    assert len(chunks) == 3
