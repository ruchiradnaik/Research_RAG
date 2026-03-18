from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from psycopg.types.json import Jsonb

from config.settings import get_settings
from core.embeddings.service import EmbeddingService
from core.ingestion.chunker import TextChunk, chunk_pages
from core.ingestion.pdf_loader import iter_pdf_windows, load_pdf_metadata
from core.vision.figure_extractor import ExtractedFigure, extract_figures_in_window
from core.vision.ocr import TesseractOCREngine
from core.vision.summarizer import build_figure_summarizer
from db.database import Database
from utils.helpers import compute_file_hash, copy_to_directory
from utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass(slots=True)
class IngestionResult:
    document_id: str
    file_name: str
    stored_path: str
    page_count: int
    chunk_count: int
    figure_count: int
    status: str
    skipped: bool = False


class IngestionService:
    def __init__(self, database: Database | None = None) -> None:
        self.settings = get_settings()
        self.database = database or Database()
        self.embedding_service = EmbeddingService(self.database)
        self.ocr_engine = TesseractOCREngine(
            enabled=self.settings.enable_ocr,
            tesseract_cmd=self.settings.tesseract_cmd,
            tessdata_prefix=self.settings.tessdata_prefix,
        )
        self.figure_summarizer = build_figure_summarizer()

    def ingest_many(
        self,
        pdf_paths: Sequence[str | Path],
        *,
        force_reprocess: bool = False,
    ) -> list[IngestionResult]:
        results: list[IngestionResult] = []
        for pdf_path in pdf_paths:
            results.append(self.ingest_pdf(pdf_path, force_reprocess=force_reprocess))
        return results

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        force_reprocess: bool = False,
    ) -> IngestionResult:
        source_path = Path(pdf_path).expanduser().resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"PDF not found: {source_path}")

        file_hash = compute_file_hash(source_path)
        stored_path = copy_to_directory(
            source_path,
            self.settings.papers_dir,
            prefix=file_hash[:12],
        )

        pdf_metadata = load_pdf_metadata(stored_path)
        document = self._upsert_document(
            file_name=source_path.name,
            file_path=str(stored_path),
            file_hash=file_hash,
            file_size_bytes=stored_path.stat().st_size,
            page_count=pdf_metadata["page_count"],
            metadata=pdf_metadata,
        )

        if document["status"] == "ready" and not force_reprocess:
            LOGGER.info("Skipping already-ingested document: %s", source_path.name)
            return IngestionResult(
                document_id=str(document["id"]),
                file_name=document["file_name"],
                stored_path=document["file_path"],
                page_count=document["page_count"] or 0,
                chunk_count=self._count_chunks(str(document["id"])),
                figure_count=self._count_figures(str(document["id"])),
                status="ready",
                skipped=True,
            )

        self._prepare_document_for_ingestion(str(document["id"]))
        job = self._create_ingestion_job(
            document_id=str(document["id"]),
            total_pages=pdf_metadata["page_count"],
        )

        total_chunks = 0
        total_figures = 0
        next_chunk_index = 0
        next_figure_index = 0
        seen_figure_hashes: set[str] = set()
        figure_output_dir = self.settings.figures_dir / file_hash[:12]

        try:
            for window in iter_pdf_windows(
                stored_path,
                self.settings.ingestion_page_window,
            ):
                chunks = chunk_pages(
                    window.pages,
                    chunk_size_chars=self.settings.chunk_size_chars,
                    chunk_overlap_chars=self.settings.chunk_overlap_chars,
                    starting_index=next_chunk_index,
                )
                next_chunk_index += len(chunks)

                if chunks:
                    self._insert_chunks(str(document["id"]), window.start_page, window.end_page, chunks)
                    self.embedding_service.embed_chunks(str(document["id"]), chunks)
                    total_chunks += len(chunks)

                figures = extract_figures_in_window(
                    stored_path,
                    start_page=window.start_page,
                    end_page=window.end_page,
                    output_directory=figure_output_dir,
                    starting_figure_index=next_figure_index,
                    min_width=self.settings.min_figure_width,
                    min_height=self.settings.min_figure_height,
                    ocr_engine=self.ocr_engine,
                    page_texts={page.page_number: page.text for page in window.pages},
                )
                figures = [figure for figure in figures if figure.image_hash not in seen_figure_hashes]
                for figure in figures:
                    seen_figure_hashes.add(figure.image_hash)
                    figure.figure_summary = self.figure_summarizer.summarize(figure) or figure.figure_summary

                next_figure_index += len(figures)

                if figures:
                    self._insert_figures(str(document["id"]), figures)
                    self.embedding_service.embed_figures(str(document["id"]), figures)
                    total_figures += len(figures)

                self._update_ingestion_job_progress(
                    job_id=str(job["id"]),
                    processed_pages=window.end_page,
                    total_chunks=total_chunks,
                    processed_chunks=total_chunks,
                    total_figures=total_figures,
                    processed_figures=total_figures,
                    last_completed_page=window.end_page,
                )

            self._mark_document_ready(str(document["id"]))
            self._complete_ingestion_job(
                job_id=str(job["id"]),
                processed_pages=pdf_metadata["page_count"],
                total_chunks=total_chunks,
                processed_chunks=total_chunks,
                total_figures=total_figures,
                processed_figures=total_figures,
                last_completed_page=pdf_metadata["page_count"],
            )

            LOGGER.info(
                "Ingested %s pages from %s into %s chunks and %s figures",
                pdf_metadata["page_count"],
                source_path.name,
                total_chunks,
                total_figures,
            )
            return IngestionResult(
                document_id=str(document["id"]),
                file_name=document["file_name"],
                stored_path=document["file_path"],
                page_count=pdf_metadata["page_count"],
                chunk_count=total_chunks,
                figure_count=total_figures,
                status="ready",
            )
        except Exception as exc:
            self._mark_document_failed(str(document["id"]), str(exc))
            self._fail_ingestion_job(str(job["id"]), str(exc))
            raise

    def _upsert_document(
        self,
        *,
        file_name: str,
        file_path: str,
        file_hash: str,
        file_size_bytes: int,
        page_count: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return self.database.fetch_one(
            """
            INSERT INTO documents (
                file_name,
                file_path,
                file_hash,
                file_size_bytes,
                page_count,
                status,
                metadata,
                error_message,
                processed_at
            )
            VALUES (%s, %s, %s, %s, %s, 'pending', %s, NULL, NULL)
            ON CONFLICT (file_hash) DO UPDATE
            SET
                file_name = EXCLUDED.file_name,
                file_path = EXCLUDED.file_path,
                file_size_bytes = EXCLUDED.file_size_bytes,
                page_count = EXCLUDED.page_count,
                metadata = EXCLUDED.metadata
            RETURNING *
            """,
            (
                file_name,
                file_path,
                file_hash,
                file_size_bytes,
                page_count,
                Jsonb(metadata),
            ),
        )

    def _prepare_document_for_ingestion(self, document_id: str) -> None:
        self.database.execute(
            "DELETE FROM chunks WHERE document_id = %s",
            (document_id,),
        )
        self.database.execute(
            "DELETE FROM figures WHERE document_id = %s",
            (document_id,),
        )
        self.database.execute(
            """
            UPDATE documents
            SET status = 'processing', error_message = NULL, processed_at = NULL
            WHERE id = %s
            """,
            (document_id,),
        )

    def _mark_document_ready(self, document_id: str) -> None:
        self.database.execute(
            """
            UPDATE documents
            SET status = 'ready', error_message = NULL, processed_at = NOW()
            WHERE id = %s
            """,
            (document_id,),
        )

    def _mark_document_failed(self, document_id: str, error_message: str) -> None:
        self.database.execute(
            """
            UPDATE documents
            SET status = 'failed', error_message = %s
            WHERE id = %s
            """,
            (error_message, document_id),
        )

    def _create_ingestion_job(self, document_id: str, total_pages: int) -> dict[str, Any]:
        return self.database.fetch_one(
            """
            INSERT INTO ingestion_jobs (
                document_id,
                status,
                total_pages,
                started_at,
                checkpoint
            )
            VALUES (%s, 'running', %s, NOW(), %s)
            RETURNING *
            """,
            (
                document_id,
                total_pages,
                Jsonb({"last_completed_page": 0}),
            ),
        )

    def _update_ingestion_job_progress(
        self,
        *,
        job_id: str,
        processed_pages: int,
        total_chunks: int,
        processed_chunks: int,
        total_figures: int,
        processed_figures: int,
        last_completed_page: int,
    ) -> None:
        self.database.execute(
            """
            UPDATE ingestion_jobs
            SET
                processed_pages = %s,
                total_chunks = %s,
                processed_chunks = %s,
                total_figures = %s,
                processed_figures = %s,
                last_completed_page = %s,
                checkpoint = %s
            WHERE id = %s
            """,
            (
                processed_pages,
                total_chunks,
                processed_chunks,
                total_figures,
                processed_figures,
                last_completed_page,
                Jsonb(
                    {
                        "last_completed_page": last_completed_page,
                        "processed_chunks": processed_chunks,
                        "processed_figures": processed_figures,
                    }
                ),
                job_id,
            ),
        )

    def _complete_ingestion_job(
        self,
        *,
        job_id: str,
        processed_pages: int,
        total_chunks: int,
        processed_chunks: int,
        total_figures: int,
        processed_figures: int,
        last_completed_page: int,
    ) -> None:
        self.database.execute(
            """
            UPDATE ingestion_jobs
            SET
                status = 'completed',
                processed_pages = %s,
                total_chunks = %s,
                processed_chunks = %s,
                total_figures = %s,
                processed_figures = %s,
                last_completed_page = %s,
                checkpoint = %s,
                finished_at = NOW()
            WHERE id = %s
            """,
            (
                processed_pages,
                total_chunks,
                processed_chunks,
                total_figures,
                processed_figures,
                last_completed_page,
                Jsonb(
                    {
                        "last_completed_page": last_completed_page,
                        "processed_chunks": processed_chunks,
                        "processed_figures": processed_figures,
                    }
                ),
                job_id,
            ),
        )

    def _fail_ingestion_job(self, job_id: str, error_message: str) -> None:
        self.database.execute(
            """
            UPDATE ingestion_jobs
            SET status = 'failed', error_message = %s, finished_at = NOW()
            WHERE id = %s
            """,
            (error_message, job_id),
        )

    def _insert_chunks(
        self,
        document_id: str,
        window_start_page: int,
        window_end_page: int,
        chunks: Sequence[TextChunk],
    ) -> None:
        rows = [
            (
                document_id,
                chunk.page_number,
                chunk.chunk_index,
                chunk.chunk_text,
                chunk.chunk_hash,
                chunk.token_count,
                Jsonb(
                    {
                        **chunk.metadata,
                        "window_start_page": window_start_page,
                        "window_end_page": window_end_page,
                    }
                ),
            )
            for chunk in chunks
        ]

        self.database.executemany(
            """
            INSERT INTO chunks (
                document_id,
                page_number,
                chunk_index,
                chunk_text,
                chunk_hash,
                token_count,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, chunk_hash) DO NOTHING
            """,
            rows,
        )

    def _insert_figures(
        self,
        document_id: str,
        figures: Sequence[ExtractedFigure],
    ) -> None:
        rows = [
            (
                document_id,
                figure.page_number,
                figure.figure_index,
                figure.image_path,
                figure.image_hash,
                figure.ocr_text or None,
                figure.figure_caption or None,
                figure.surrounding_text or None,
                figure.figure_summary or None,
                Jsonb(figure.metadata),
            )
            for figure in figures
        ]

        self.database.executemany(
            """
            INSERT INTO figures (
                document_id,
                page_number,
                figure_index,
                image_path,
                image_hash,
                ocr_text,
                figure_caption,
                surrounding_text,
                figure_summary,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id, image_hash) DO NOTHING
            """,
            rows,
        )

    def _count_chunks(self, document_id: str) -> int:
        result = self.database.fetch_one(
            "SELECT COUNT(*) AS chunk_count FROM chunks WHERE document_id = %s",
            (document_id,),
        )
        return int(result["chunk_count"]) if result else 0

    def _count_figures(self, document_id: str) -> int:
        result = self.database.fetch_one(
            "SELECT COUNT(*) AS figure_count FROM figures WHERE document_id = %s",
            (document_id,),
        )
        return int(result["figure_count"]) if result else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest one or more research PDFs into PostgreSQL.")
    parser.add_argument("pdf_paths", nargs="+", help="Path(s) to PDF files to ingest")
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Reprocess a document even if it already exists in the database",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = IngestionService()
    results = service.ingest_many(args.pdf_paths, force_reprocess=args.force_reprocess)

    for result in results:
        state = "skipped" if result.skipped else result.status
        print(
            f"{result.file_name}: {state} | pages={result.page_count} | chunks={result.chunk_count} | figures={result.figure_count} | stored={result.stored_path}"
        )


if __name__ == "__main__":
    main()
