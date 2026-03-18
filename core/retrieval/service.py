from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Sequence

from config.settings import get_settings
from core.cache.redis_cache import RedisCache
from core.retrieval.bm25_search import KeywordSearcher
from core.retrieval.hybrid import ReciprocalRankFusion
from core.retrieval.reranker import HeuristicReranker
from core.retrieval.types import RetrievalResult
from core.retrieval.vector_search import VectorSearcher
from db.database import Database


class RetrievalService:
    def __init__(self, database: Database | None = None) -> None:
        self.settings = get_settings()
        self.database = database or Database()
        self.vector_searcher = VectorSearcher(self.database)
        self.keyword_searcher = KeywordSearcher(self.database)
        self.fuser = ReciprocalRankFusion()
        self.reranker = HeuristicReranker()
        self.cache = RedisCache()

    def search(
        self,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        text_limit: int = 8,
        figure_limit: int = 4,
        final_limit: int = 8,
    ) -> list[RetrievalResult]:
        cache_key = self.cache.make_key(
            "retrieval:search",
            {
                "query": query,
                "document_ids": list(document_ids or []),
                "text_limit": text_limit,
                "figure_limit": figure_limit,
                "final_limit": final_limit,
                "corpus_fingerprint": self._build_corpus_fingerprint(document_ids),
            },
        )
        cached_results = self.cache.get_json(cache_key)
        if isinstance(cached_results, list):
            return [RetrievalResult(**result) for result in cached_results]

        vector_text = self.vector_searcher.search_text(query, limit=text_limit, document_ids=document_ids)
        keyword_text = self.keyword_searcher.search_text(query, limit=text_limit, document_ids=document_ids)
        vector_figures = self.vector_searcher.search_figures(query, limit=figure_limit, document_ids=document_ids)
        keyword_figures = self.keyword_searcher.search_figures(query, limit=figure_limit, document_ids=document_ids)

        fused = self.fuser.fuse([vector_text, keyword_text, vector_figures, keyword_figures])
        reranked = self.reranker.rerank(query, fused, limit=final_limit)
        self.cache.set_json(
            cache_key,
            [asdict(result) for result in reranked],
            ttl_seconds=self.settings.retrieval_cache_ttl_seconds,
        )
        return reranked

    def _build_corpus_fingerprint(self, document_ids: Sequence[str] | None) -> dict[str, str | int | None]:
        if document_ids:
            row = self.database.fetch_one(
                """
                SELECT
                    COUNT(*)::int AS document_count,
                    MAX(processed_at)::text AS latest_processed_at,
                    MAX(uploaded_at)::text AS latest_uploaded_at
                FROM documents
                WHERE status = 'ready' AND id = ANY(%s::uuid[])
                """,
                (list(document_ids),),
            )
        else:
            row = self.database.fetch_one(
                """
                SELECT
                    COUNT(*)::int AS document_count,
                    MAX(processed_at)::text AS latest_processed_at,
                    MAX(uploaded_at)::text AS latest_uploaded_at
                FROM documents
                WHERE status = 'ready'
                """
            )

        return {
            "document_count": row.get("document_count", 0) if row else 0,
            "latest_processed_at": row.get("latest_processed_at") if row else None,
            "latest_uploaded_at": row.get("latest_uploaded_at") if row else None,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hybrid retrieval against the ingested research corpus.")
    parser.add_argument("query", help="Natural language query to search for")
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Maximum number of final results to return",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = RetrievalService()
    results = service.search(args.query, final_limit=args.limit)

    if not results:
        print("No retrieval results found.")
        return

    for index, result in enumerate(results, start=1):
        preview = " ".join(result.content.split())[:220]
        print(
            f"{index}. [{result.source_type}] page={result.page_number} score={result.score:.4f} id={result.source_id}\n"
            f"   {preview}"
        )


if __name__ == "__main__":
    main()
