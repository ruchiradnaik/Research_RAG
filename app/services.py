from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
from typing import Any, Sequence

from psycopg.types.json import Jsonb

from config.settings import get_settings
from core.generation.llm import OpenAIAnswerGenerator
from core.ingestion.service import IngestionResult, IngestionService
from core.retrieval.service import RetrievalService
from core.retrieval.types import RetrievalResult
from db.database import Database


FOLLOW_UP_REFERENCE_PHRASES = (
    "this figure",
    "that figure",
    "this graph",
    "that graph",
    "this chart",
    "that chart",
    "this diagram",
    "that diagram",
    "this image",
    "that image",
    "this table",
    "that table",
)
FOLLOW_UP_INTENT_KEYWORDS = (
    "explain",
    "describe",
    "elaborate",
    "deeper",
    "depth",
    "detail",
    "properly",
    "tell me more",
)
GROUNDING_TERM_RE = re.compile(r"[A-Za-z0-9_]+")
GROUNDING_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "could",
    "describe",
    "did",
    "do",
    "does",
    "explain",
    "figure",
    "for",
    "from",
    "give",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "of",
    "on",
    "or",
    "properly",
    "show",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}


class ResearchRAGAppService:
    def __init__(self, database: Database | None = None) -> None:
        self.settings = get_settings()
        self.database = database or Database()
        self.ingestion_service = IngestionService(self.database)
        self.retrieval_service = RetrievalService(self.database)
        self._answer_generator: OpenAIAnswerGenerator | None = None

    def ingest_files(
        self,
        pdf_paths: Sequence[str | Path],
        *,
        force_reprocess: bool = False,
    ) -> list[IngestionResult]:
        return self.ingestion_service.ingest_many(
            pdf_paths,
            force_reprocess=force_reprocess,
        )

    def list_documents(self) -> list[dict[str, Any]]:
        return self.database.fetch_all(
            """
            SELECT
                d.id::text AS id,
                d.file_name,
                d.file_path,
                d.status,
                d.page_count,
                d.error_message,
                d.uploaded_at,
                d.processed_at,
                COALESCE(chunk_counts.chunk_count, 0) AS chunk_count,
                COALESCE(figure_counts.figure_count, 0) AS figure_count
            FROM documents d
            LEFT JOIN (
                SELECT document_id, COUNT(*) AS chunk_count
                FROM chunks
                GROUP BY document_id
            ) AS chunk_counts
                ON chunk_counts.document_id = d.id
            LEFT JOIN (
                SELECT document_id, COUNT(*) AS figure_count
                FROM figures
                GROUP BY document_id
            ) AS figure_counts
                ON figure_counts.document_id = d.id
            ORDER BY d.uploaded_at DESC
            """
        )

    def list_ready_documents(self) -> list[dict[str, Any]]:
        return [document for document in self.list_documents() if document["status"] == "ready"]

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        return self.database.fetch_all(
            """
            SELECT
                s.id::text AS id,
                s.title,
                s.metadata,
                s.created_at,
                s.updated_at,
                COALESCE(message_counts.message_count, 0) AS message_count
            FROM chat_sessions s
            LEFT JOIN (
                SELECT session_id, COUNT(*) AS message_count
                FROM chat_messages
                GROUP BY session_id
            ) AS message_counts
                ON message_counts.session_id = s.id
            ORDER BY s.updated_at DESC, s.created_at DESC
            """
        )

    def create_chat_session(self, title: str = "New Chat") -> dict[str, Any]:
        return self.database.fetch_one(
            """
            INSERT INTO chat_sessions (title)
            VALUES (%s)
            RETURNING id::text AS id, title, metadata, created_at, updated_at
            """,
            (title,),
        )

    def get_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        return self.database.fetch_all(
            """
            SELECT
                id::text AS id,
                session_id::text AS session_id,
                role,
                content,
                ARRAY(SELECT unnest(source_chunk_ids)::text) AS source_chunk_ids,
                ARRAY(SELECT unnest(source_figure_ids)::text) AS source_figure_ids,
                metadata,
                created_at
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at ASC
            """,
            (session_id,),
        )

    def ask_question(
        self,
        *,
        session_id: str,
        query: str,
        document_ids: Sequence[str] | None = None,
        retrieval_limit: int = 4,
    ) -> dict[str, Any]:
        prepared = self.prepare_question(
            session_id=session_id,
            query=query,
            document_ids=document_ids,
            retrieval_limit=retrieval_limit,
        )

        if prepared["results"]:
            generated = self.answer_generator.answer(
                prepared["query"],
                prepared["results"],
                conversation_history=prepared["conversation_history"],
            )
            answer_text = generated.answer
        else:
            answer_text = prepared["fallback_answer"]

        assistant_message = self.save_assistant_answer(
            session_id=session_id,
            query=prepared["query"],
            retrieval_query=prepared["retrieval_query"],
            document_ids=document_ids,
            results=prepared["results"],
            answer_text=answer_text,
        )

        return {
            "message": assistant_message,
            "results": prepared["results"],
            "answer": answer_text,
        }

    def prepare_question(
        self,
        *,
        session_id: str,
        query: str,
        document_ids: Sequence[str] | None = None,
        retrieval_limit: int = 4,
    ) -> dict[str, Any]:
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")

        recent_messages = self._get_recent_messages(
            session_id,
            limit=self.settings.conversation_history_messages,
        )
        retrieval_query = self._build_retrieval_query(normalized_query, recent_messages)
        self._maybe_update_session_title(session_id, normalized_query)
        self._insert_message(session_id=session_id, role="user", content=normalized_query)

        results = self.retrieval_service.search(
            retrieval_query,
            document_ids=document_ids,
            final_limit=retrieval_limit,
        )

        grounded_results = self._filter_grounded_results(normalized_query, results)

        return {
            "query": normalized_query,
            "retrieval_query": retrieval_query,
            "results": grounded_results,
            "conversation_history": [
                {"role": message["role"], "content": message["content"]}
                for message in recent_messages
            ],
            "fallback_answer": self._build_out_of_scope_response(),
        }

    def save_assistant_answer(
        self,
        *,
        session_id: str,
        query: str,
        retrieval_query: str,
        document_ids: Sequence[str] | None,
        results: Sequence[RetrievalResult],
        answer_text: str,
    ) -> dict[str, Any]:
        assistant_message = self._insert_message(
            session_id=session_id,
            role="assistant",
            content=answer_text,
            source_chunk_ids=[result.source_id for result in results if result.source_type == "chunk"],
            source_figure_ids=[result.source_id for result in results if result.source_type == "figure"],
            metadata={
                "query": query,
                "retrieval_query": retrieval_query,
                "grounded": bool(results),
                "selected_document_ids": list(document_ids or []),
                "sources": [self._serialize_result(result) for result in results],
            },
        )

        self._touch_session(session_id)
        return assistant_message

    def _filter_grounded_results(
        self,
        query: str,
        results: Sequence[RetrievalResult],
    ) -> list[RetrievalResult]:
        if not results:
            return []

        query_terms = self._extract_grounding_terms(query)
        if not query_terms:
            return list(results)

        scored_results: list[RetrievalResult] = []
        for result in results:
            content_terms = self._extract_grounding_terms(result.content)
            overlap = len(query_terms & content_terms)
            if overlap > 0 or result.score >= self.settings.grounded_score_threshold:
                scored_results.append(result)

        return scored_results

    def _get_recent_messages(self, session_id: str, *, limit: int) -> list[dict[str, Any]]:
        rows = self.database.fetch_all(
            """
            SELECT
                role,
                content,
                metadata,
                created_at
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (session_id, limit),
        )
        return list(reversed(rows))

    def _build_retrieval_query(
        self,
        query: str,
        recent_messages: Sequence[dict[str, Any]],
    ) -> str:
        if not self._looks_like_contextual_follow_up(query):
            return query

        recent_focus = self._extract_recent_focus(recent_messages)
        if not recent_focus:
            return query

        focus_description = self._describe_recent_focus(recent_focus)
        if not focus_description:
            return query

        return f"{query}\n\nRecent conversation focus:\n{focus_description}"

    def _looks_like_contextual_follow_up(self, query: str) -> bool:
        normalized = query.lower().strip()
        if any(phrase in normalized for phrase in FOLLOW_UP_REFERENCE_PHRASES):
            return True

        short_query = len(normalized.split()) <= 14
        refers_back = any(token in normalized.split() for token in ("this", "that", "it", "its"))
        asks_for_explanation = any(keyword in normalized for keyword in FOLLOW_UP_INTENT_KEYWORDS)
        return short_query and refers_back and asks_for_explanation

    def _extract_recent_focus(
        self,
        recent_messages: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        for message in reversed(recent_messages):
            metadata = message.get("metadata") or {}
            sources = metadata.get("sources") or []
            figure_source = next((source for source in sources if source.get("source_type") == "figure"), None)
            if figure_source:
                return figure_source
            if sources:
                return sources[0]
        return None

    def _describe_recent_focus(self, focus: dict[str, Any]) -> str:
        source_type = focus.get("source_type", "source")
        page_number = focus.get("page_number")
        metadata = focus.get("metadata") or {}
        parts = [f"Most recent referenced {source_type} is on page {page_number}."]

        if source_type == "figure":
            caption = metadata.get("figure_caption")
            summary = metadata.get("figure_summary") or focus.get("content")
            if caption:
                parts.append(f"Caption: {caption}")
            if summary:
                parts.append(f"Summary: {summary}")
        else:
            content = focus.get("content")
            if content:
                parts.append(f"Excerpt: {content}")

        return "\n".join(part for part in parts if part)

    def _extract_grounding_terms(self, text: str) -> set[str]:
        return {
            term.lower()
            for term in GROUNDING_TERM_RE.findall(text)
            if len(term) >= 3 and term.lower() not in GROUNDING_STOPWORDS
        }

    def _build_out_of_scope_response(self) -> str:
        return (
            "I could not find an answer to that in the uploaded research papers. "
            "Try asking about the document content, figures, methods, results, or conclusions."
        )

    def _insert_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        source_chunk_ids: Sequence[str] | None = None,
        source_figure_ids: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.database.fetch_one(
            """
            INSERT INTO chat_messages (
                session_id,
                role,
                content,
                source_chunk_ids,
                source_figure_ids,
                metadata
            )
            VALUES (%s, %s, %s, %s::uuid[], %s::uuid[], %s)
            RETURNING
                id::text AS id,
                session_id::text AS session_id,
                role,
                content,
                ARRAY(SELECT unnest(source_chunk_ids)::text) AS source_chunk_ids,
                ARRAY(SELECT unnest(source_figure_ids)::text) AS source_figure_ids,
                metadata,
                created_at
            """,
            (
                session_id,
                role,
                content,
                list(source_chunk_ids or []),
                list(source_figure_ids or []),
                Jsonb(metadata or {}),
            ),
        )

    def _maybe_update_session_title(self, session_id: str, query: str) -> None:
        current_session = self.database.fetch_one(
            "SELECT title FROM chat_sessions WHERE id = %s",
            (session_id,),
        )
        if current_session and current_session["title"] == "New Chat":
            title = query[:60].strip()
            self.database.execute(
                "UPDATE chat_sessions SET title = %s WHERE id = %s",
                (title or "New Chat", session_id),
            )

    def _touch_session(self, session_id: str) -> None:
        self.database.execute(
            "UPDATE chat_sessions SET updated_at = NOW() WHERE id = %s",
            (session_id,),
        )

    def _serialize_result(self, result: RetrievalResult) -> dict[str, Any]:
        payload = asdict(result)
        payload["metadata"] = payload.get("metadata") or {}
        return payload

    def serialize_results(self, results: Sequence[RetrievalResult]) -> list[dict[str, Any]]:
        return [self._serialize_result(result) for result in results]

    @property
    def answer_generator(self) -> OpenAIAnswerGenerator:
        if self._answer_generator is None:
            self._answer_generator = OpenAIAnswerGenerator()
        return self._answer_generator
