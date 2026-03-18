from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import fitz

from utils.helpers import ensure_directory, normalize_text


CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?\s*\d+[\s:.\-].*)$", re.IGNORECASE)


@dataclass(slots=True)
class ExtractedFigure:
    page_number: int
    figure_index: int
    image_path: str
    image_hash: str
    ocr_text: str
    figure_caption: str
    surrounding_text: str
    figure_summary: str
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_figures_in_window(
    pdf_path: str | Path,
    *,
    start_page: int,
    end_page: int,
    output_directory: str | Path,
    starting_figure_index: int = 0,
    min_width: int = 120,
    min_height: int = 120,
    ocr_engine: Any | None = None,
    page_texts: dict[int, str] | None = None,
) -> list[ExtractedFigure]:
    path = Path(pdf_path)
    output_dir = ensure_directory(Path(output_directory))
    figures: list[ExtractedFigure] = []
    current_figure_index = starting_figure_index

    with fitz.open(path) as document:
        for page_number in range(start_page, end_page + 1):
            page = document.load_page(page_number - 1)
            raw_page_text = (page_texts or {}).get(page_number) or page.get_text("text", sort=True)
            normalized_page_text = normalize_text(raw_page_text)
            caption_candidates = _extract_caption_candidates(raw_page_text)
            image_infos = page.get_image_info(xrefs=True)

            for page_figure_index, image_info in enumerate(image_infos):
                width = int(image_info.get("width", 0) or 0)
                height = int(image_info.get("height", 0) or 0)
                xref = int(image_info.get("xref", 0) or 0)

                if xref <= 0 or width < min_width or height < min_height:
                    continue

                image_data = document.extract_image(xref)
                image_bytes = image_data.get("image")
                image_ext = image_data.get("ext", "png")

                if not image_bytes:
                    continue

                image_hash = hashlib.sha256(image_bytes).hexdigest()
                image_path = output_dir / f"page_{page_number:04d}_figure_{page_figure_index:03d}.{image_ext}"

                if not image_path.exists():
                    image_path.write_bytes(image_bytes)

                caption = _select_caption(caption_candidates, page_figure_index)
                surrounding_text = _build_surrounding_text(normalized_page_text, caption)
                ocr_text = normalize_text(ocr_engine.extract_text(image_path)) if ocr_engine else ""
                figure_summary = _build_figure_summary(caption, ocr_text, surrounding_text)

                figures.append(
                    ExtractedFigure(
                        page_number=page_number,
                        figure_index=current_figure_index,
                        image_path=str(image_path),
                        image_hash=image_hash,
                        ocr_text=ocr_text,
                        figure_caption=caption,
                        surrounding_text=surrounding_text,
                        figure_summary=figure_summary,
                        metadata={
                            "width": width,
                            "height": height,
                            "xref": xref,
                            "bbox": image_info.get("bbox"),
                            "digest": _normalize_digest(image_info.get("digest")),
                            "page_figure_index": page_figure_index,
                            "file_ext": image_ext,
                        },
                    )
                )
                current_figure_index += 1

    return figures


def _extract_caption_candidates(page_text: str) -> list[str]:
    if not page_text:
        return []

    candidates: list[str] = []
    for line in page_text.splitlines():
        normalized_line = normalize_text(line)
        if CAPTION_RE.match(normalized_line):
            candidates.append(normalized_line)
    return candidates


def _select_caption(captions: list[str], figure_position: int) -> str:
    if not captions:
        return ""

    if figure_position < len(captions):
        return captions[figure_position]

    return captions[-1]


def _build_surrounding_text(page_text: str, caption: str, max_length: int = 700) -> str:
    if not page_text:
        return ""

    if caption and caption in page_text:
        start = max(page_text.index(caption) - 250, 0)
        end = min(start + max_length, len(page_text))
        return normalize_text(page_text[start:end])

    return normalize_text(page_text[:max_length])


def _build_figure_summary(caption: str, ocr_text: str, surrounding_text: str) -> str:
    parts = [
        f"Caption: {caption}" if caption else "",
        f"OCR: {ocr_text}" if ocr_text else "",
        f"Context: {surrounding_text}" if surrounding_text else "",
    ]
    return normalize_text(" ".join(part for part in parts if part))


def _normalize_digest(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, bytes):
        return value.hex()

    return str(value)
