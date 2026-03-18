from __future__ import annotations

from typing import Sequence

from config.settings import get_settings
from core.embeddings.embedder import build_text_embedder
from core.embeddings.service import vector_to_pgvector
from core.retrieval.types import RetrievalResult
from db.database import Database


class VectorSearcher:
    def __init__(self, database: Database | None = None) -> None:
        settings = get_settings()
        self.database = database or Database()
        self.text_embedder = build_text_embedder(settings.text_embedding_dimensions)
        self.figure_query_embedder = build_text_embedder(settings.image_embedding_dimensions)

    def search_text(
        self,
        query: str,
        *,
        limit: int = 8,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        embedding = self.text_embedder.embed_text(query)
        if embedding is None:
            return []

        filter_sql, filter_params = _build_document_filter(document_ids)
        rows = self.database.fetch_all(
            f"""
            SELECT
                id::text AS source_id,
                document_id::text AS document_id,
                page_number,
                chunk_text AS content,
                (1 - (embedding <=> %s::vector))::float8 AS score,
                metadata
            FROM chunks
            WHERE embedding IS NOT NULL
            {filter_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (
                vector_to_pgvector(embedding),
                *filter_params,
                vector_to_pgvector(embedding),
                limit,
            ),
        )
        return [_row_to_result("chunk", row) for row in rows]

    def search_figures(
        self,
        query: str,
        *,
        limit: int = 6,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievalResult]:
        embedding = self.figure_query_embedder.embed_text(query)
        if embedding is None:
            return []

        filter_sql, filter_params = _build_document_filter(document_ids)
        rows = self.database.fetch_all(
            f"""
            SELECT
                id::text AS source_id,
                document_id::text AS document_id,
                page_number,
                COALESCE(figure_summary, figure_caption, ocr_text, surrounding_text, image_path) AS content,
                (1 - (image_embedding <=> %s::vector))::float8 AS score,
                jsonb_build_object(
                    'image_path', image_path,
                    'figure_caption', figure_caption,
                    'ocr_text', ocr_text,
                    'surrounding_text', surrounding_text,
                    'figure_summary', figure_summary,
                    'metadata', metadata
                ) AS metadata
            FROM figures
            WHERE image_embedding IS NOT NULL
            {filter_sql}
            ORDER BY image_embedding <=> %s::vector
            LIMIT %s
            """,
            (
                vector_to_pgvector(embedding),
                *filter_params,
                vector_to_pgvector(embedding),
                limit,
            ),
        )
        return [_row_to_result("figure", row) for row in rows]


def _build_document_filter(document_ids: Sequence[str] | None) -> tuple[str, tuple]:
    if not document_ids:
        return "", ()

    return "AND document_id = ANY(%s::uuid[])", (list(document_ids),)


def _row_to_result(source_type: str, row: dict) -> RetrievalResult:
    return RetrievalResult(
        source_type=source_type,
        source_id=row["source_id"],
        document_id=row["document_id"],
        page_number=int(row["page_number"]),
        content=row["content"],
        score=float(row["score"] or 0.0),
        metadata=row.get("metadata") or {},
    )
