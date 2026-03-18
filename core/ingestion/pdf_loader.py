from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import fitz


@dataclass(slots=True)
class PDFPage:
    page_number: int
    text: str
    width: float
    height: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PDFWindow:
    start_page: int
    end_page: int
    pages: list[PDFPage]


def load_pdf_metadata(pdf_path: str | Path) -> dict[str, Any]:
    path = Path(pdf_path)
    with fitz.open(path) as document:
        metadata = document.metadata or {}
        return {
            "page_count": document.page_count,
            "title": metadata.get("title"),
            "author": metadata.get("author"),
            "subject": metadata.get("subject"),
            "keywords": metadata.get("keywords"),
        }


def iter_pdf_windows(pdf_path: str | Path, window_size: int) -> Iterator[PDFWindow]:
    if window_size <= 0:
        raise ValueError("window_size must be greater than 0")

    path = Path(pdf_path)

    with fitz.open(path) as document:
        pages: list[PDFPage] = []
        window_start = 1

        for page_index, page in enumerate(document, start=1):
            rect = page.rect
            pages.append(
                PDFPage(
                    page_number=page_index,
                    text=page.get_text("text", sort=True),
                    width=rect.width,
                    height=rect.height,
                    metadata={
                        "rotation": page.rotation,
                    },
                )
            )

            if len(pages) == window_size:
                yield PDFWindow(start_page=window_start, end_page=page_index, pages=pages)
                pages = []
                window_start = page_index + 1

        if pages:
            yield PDFWindow(
                start_page=window_start,
                end_page=pages[-1].page_number,
                pages=pages,
            )
