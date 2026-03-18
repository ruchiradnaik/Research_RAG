from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from core.ingestion.pdf_loader import PDFPage
from utils.helpers import compute_text_hash, estimate_token_count, normalize_text


@dataclass(slots=True)
class TextChunk:
    page_number: int
    chunk_index: int
    chunk_text: str
    chunk_hash: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_pages(
    pages: Iterable[PDFPage],
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    starting_index: int = 0,
) -> list[TextChunk]:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be greater than 0")

    if chunk_overlap_chars < 0:
        raise ValueError("chunk_overlap_chars cannot be negative")

    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")

    chunks: list[TextChunk] = []
    current_index = starting_index

    for page in pages:
        normalized_text = normalize_text(page.text)
        if not normalized_text:
            continue

        start = 0
        text_length = len(normalized_text)

        while start < text_length:
            proposed_end = min(start + chunk_size_chars, text_length)
            end = _find_chunk_end(normalized_text, start, proposed_end)
            chunk_text = normalized_text[start:end].strip()

            if chunk_text:
                chunks.append(
                    TextChunk(
                        page_number=page.page_number,
                        chunk_index=current_index,
                        chunk_text=chunk_text,
                        chunk_hash=compute_text_hash(
                            f"{page.page_number}:{current_index}:{chunk_text}"
                        ),
                        token_count=estimate_token_count(chunk_text),
                        metadata={
                            "char_start": start,
                            "char_end": end,
                            "page_width": page.width,
                            "page_height": page.height,
                        },
                    )
                )
                current_index += 1

            if end >= text_length:
                break

            start = max(end - chunk_overlap_chars, start + 1)

    return chunks


def _find_chunk_end(text: str, start: int, proposed_end: int) -> int:
    if proposed_end >= len(text):
        return len(text)

    boundary = text.rfind(" ", start, proposed_end)
    min_boundary = start + ((proposed_end - start) // 2)

    if boundary >= min_boundary:
        return boundary

    return proposed_end
