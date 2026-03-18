from __future__ import annotations

from typing import Iterable

from core.retrieval.types import RetrievalResult


class ReciprocalRankFusion:
    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(self, ranked_lists: Iterable[list[RetrievalResult]]) -> list[RetrievalResult]:
        combined: dict[tuple[str, str], RetrievalResult] = {}
        fused_scores: dict[tuple[str, str], float] = {}

        for ranked_list in ranked_lists:
            for rank, item in enumerate(ranked_list, start=1):
                key = (item.source_type, item.source_id)
                fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (self.k + rank))

                if key not in combined:
                    combined[key] = RetrievalResult(
                        source_type=item.source_type,
                        source_id=item.source_id,
                        document_id=item.document_id,
                        page_number=item.page_number,
                        content=item.content,
                        score=item.score,
                        metadata=dict(item.metadata),
                    )

        for key, item in combined.items():
            item.score = fused_scores[key]

        return sorted(
            combined.values(),
            key=lambda item: (item.score, -item.page_number),
            reverse=True,
        )
