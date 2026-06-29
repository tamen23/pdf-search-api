"""PDF text extraction.

Extracts text from PDF files page by page using PyMuPDF. Keeping extraction
page-aware lets every downstream chunk carry an accurate page number, which the
search API needs to point analysts back to the source location.

We deliberately do *not* attempt aggressive cleaning of headers, footers or
other artefacts: the brief explicitly values approach over perfect extraction,
and over-cleaning real-world documents risks dropping legitimate content.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass(frozen=True)
class Page:
    """A single extracted page of a document.

    Attributes:
        document_name: File name of the source PDF (e.g. ``"report.pdf"``).
        page_number: 1-based page number within the document.
        text: Raw extracted text for the page.
    """

    document_name: str
    page_number: int
    text: str


def iter_pdf_paths(folder: Path) -> list[Path]:
    """Return the sorted list of PDF files directly inside ``folder``.

    Sorting gives deterministic, reproducible ingestion ordering. Matching is
    case-insensitive so ``.PDF`` files are included.
    """
    if not folder.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {folder}")

    pdfs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
    return sorted(pdfs, key=lambda p: p.name)


def extract_pages(pdf_path: Path) -> list[Page]:
    """Extract text from a single PDF, one :class:`Page` per page.

    Pages whose extracted text is empty (e.g. scanned image-only pages) are
    skipped, since they yield no searchable content.
    """
    pages: list[Page] = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue
            pages.append(
                Page(
                    document_name=pdf_path.name,
                    page_number=index + 1,
                    text=text,
                )
            )
    return pages
