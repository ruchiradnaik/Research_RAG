from __future__ import annotations

import re
from typing import Sequence

from core.retrieval.types import RetrievalResult


WORD_RE = re.compile(r"[A-Za-z0-9_]+")


class HeuristicReranker:
    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        *,
        limit: int = 8,
    ) -> list[RetrievalResult]:
        query_terms = set(term.lower() for term in WORD_RE.findall(query))
        boosted_results: list[RetrievalResult] = []
        prefers_figures = any(term in query.lower() for term in ("figure", "graph", "chart", "plot", "diagram"))

        for result in results:
            content_terms = set(term.lower() for term in WORD_RE.findall(result.content))
            overlap = len(query_terms & content_terms)
            overlap_ratio = overlap / max(len(query_terms), 1)
            figure_bonus = 0.15 if prefers_figures and result.source_type == "figure" else 0.0
            result.score = round((result.score * 0.7) + (overlap_ratio * 0.3) + figure_bonus, 6)
            boosted_results.append(result)

        boosted_results.sort(key=lambda item: item.score, reverse=True)
        return boosted_results[:limit]
