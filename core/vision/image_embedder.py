from __future__ import annotations

from typing import Protocol, Sequence

from core.embeddings.embedder import DeterministicTextEmbedder
from utils.helpers import normalize_text


class FigureEmbedder(Protocol):
    def embed_figures(self, figures: Sequence[object]) -> list[list[float] | None]:
        ...


class DeterministicFigureEmbedder:
    def __init__(self, dimensions: int) -> None:
        self.text_embedder = DeterministicTextEmbedder(dimensions)

    def embed_figures(self, figures: Sequence[object]) -> list[list[float] | None]:
        return [
            self.text_embedder.embed_text(self._figure_text(figure))
            for figure in figures
        ]

    def _figure_text(self, figure: object) -> str:
        text_parts = [
            getattr(figure, "figure_caption", "") or "",
            getattr(figure, "ocr_text", "") or "",
            getattr(figure, "surrounding_text", "") or "",
            getattr(figure, "figure_summary", "") or "",
        ]
        return normalize_text(" ".join(part for part in text_parts if part))
