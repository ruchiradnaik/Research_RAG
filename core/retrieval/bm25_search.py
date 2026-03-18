from __future__ import annotations

from typing import Sequence

from core.retrieval.types import RetrievalResult
from db.database import Database


class KeywordSearcher:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    def search_text(
        self,
        query: str,
        *,
        limit: int = 8,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        return self._search_table(
            query=query,
            table_name="chunks",
            content_sql="chunk_text",
            metadata_sql="metadata",
            limit=limit,
            document_ids=document_ids,
            source_type="chunk",
        )

    def search_figures(
        self,
        query: str,
        *,
        limit: int = 6,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        return self._search_table(
            query=query,
            table_name="figures",
            content_sql="COALESCE(figure_summary, figure_caption, ocr_text, surrounding_text, image_path)",
            metadata_sql="""
                jsonb_build_object(
                    'image_path', image_path,
                    'figure_caption', figure_caption,
                    'ocr_text', ocr_text,
                    'surrounding_text', surrounding_text,
                    'figure_summary', figure_summary,
                    'metadata', metadata
                )
            """,
            limit=limit,
            document_ids=document_ids,
            source_type="figure",
        )

    def _search_table(
        self,
        *,
        query: str,
        table_name: str,
        content_sql: str,
        metadata_sql: str,
        limit: int,
        document_ids: Sequence[str] | None,
        source_type: str,
    ) -> list[RetrievalResult]:
        if not query.strip():
            return []

        filter_sql, filter_params = _build_document_filter(document_ids)
        rows = self.database.fetch_all(
            f"""
            WITH ts_query AS (
                SELECT websearch_to_tsquery('english'::regconfig, %s) AS query
            )
            SELECT
                id::text AS source_id,
                document_id::text AS document_id,
                page_number,
                {content_sql} AS content,
                ts_rank_cd(search_vector, ts_query.query)::float8 AS score,
                {metadata_sql} AS metadata
            FROM {table_name}, ts_query
            WHERE search_vector @@ ts_query.query
            {filter_sql}
            ORDER BY score DESC, page_number ASC
            LIMIT %s
            """,
            (query, *filter_params, limit),
        )
        return [
            RetrievalResult(
                source_type=source_type,
                source_id=row["source_id"],
                document_id=row["document_id"],
                page_number=int(row["page_number"]),
                content=row["content"],
                score=float(row["score"] or 0.0),
                metadata=row.get("metadata") or {},
            )
            for row in rows
        ]


def _build_document_filter(document_ids: Sequence[str] | None) -> tuple[str, tuple]:
    if not document_ids:
        return "", ()

    return "AND document_id = ANY(%s::uuid[])", (list(document_ids),)
