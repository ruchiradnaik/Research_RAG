from __future__ import annotations

from itertools import islice
from typing import Iterable, Sequence

from config.settings import get_settings
from core.embeddings.embedder import build_text_embedder
from core.ingestion.chunker import TextChunk
from core.vision.figure_extractor import ExtractedFigure
from db.database import Database


class EmbeddingService:
    def __init__(self, database: Database | None = None) -> None:
        self.settings = get_settings()
        self.database = database or Database()
        self.text_embedder = build_text_embedder(self.settings.text_embedding_dimensions)
        self.figure_embedder = build_text_embedder(self.settings.image_embedding_dimensions)

    def embed_chunks(self, document_id: str, chunks: Sequence[TextChunk]) -> None:
        for batch in batched(chunks, self.settings.embedding_batch_size):
            embeddings = self.text_embedder.embed_texts([chunk.chunk_text for chunk in batch])
            rows = [
                (vector_to_pgvector(embedding), document_id, chunk.chunk_hash)
                for chunk, embedding in zip(batch, embeddings)
                if embedding is not None
            ]

            self.database.executemany(
                """
                UPDATE chunks
                SET embedding = %s::vector
                WHERE document_id = %s AND chunk_hash = %s
                """,
                rows,
            )

    def embed_figures(self, document_id: str, figures: Sequence[ExtractedFigure]) -> None:
        for batch in batched(figures, self.settings.embedding_batch_size):
            embeddings = self.figure_embedder.embed_texts(
                [
                    " ".join(
                        part
                        for part in (
                            figure.figure_caption,
                            figure.ocr_text,
                            figure.surrounding_text,
                            figure.figure_summary,
                        )
                        if part
                    )
                    for figure in batch
                ]
            )
            rows = [
                (vector_to_pgvector(embedding), document_id, figure.image_hash)
                for figure, embedding in zip(batch, embeddings)
                if embedding is not None
            ]

            self.database.executemany(
                """
                UPDATE figures
                SET image_embedding = %s::vector
                WHERE document_id = %s AND image_hash = %s
                """,
                rows,
            )


def batched(items: Sequence, size: int) -> Iterable[Sequence]:
    if size <= 0:
        raise ValueError("size must be greater than 0")

    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def vector_to_pgvector(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in values) + "]"
