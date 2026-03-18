from __future__ import annotations

from core.cache.redis_cache import RedisCache
from config.settings import get_settings
from core.vision.figure_extractor import ExtractedFigure
from utils.logger import get_logger


LOGGER = get_logger(__name__)

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency fallback
    OpenAI = None


class FigureSummarizer:
    def summarize(self, figure: ExtractedFigure) -> str:
        return figure.figure_summary


class OpenAIFigureSummarizer(FigureSummarizer):
    def __init__(self) -> None:
        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_vision_model
        self.cache = RedisCache()
        self.cache_ttl_seconds = settings.figure_summary_cache_ttl_seconds

    def summarize(self, figure: ExtractedFigure) -> str:
        cache_key = self.cache.make_key(
            "summaries:figure",
            {
                "model": self.model,
                "image_hash": figure.image_hash,
                "caption": figure.figure_caption,
                "ocr_text": figure.ocr_text,
                "surrounding_text": figure.surrounding_text,
            },
        )
        cached_summary = self.cache.get_json(cache_key)
        if isinstance(cached_summary, str) and cached_summary.strip():
            return cached_summary

        try:
            with open(figure.image_path, "rb") as image_file:
                uploaded_file = self.client.files.create(file=image_file, purpose="vision")

            prompt = (
                "Summarize this research-paper figure for RAG retrieval.\n"
                "Focus on what the figure shows, key labels, axes, trends, compared systems, and any important result.\n"
                "Use at most 120 words.\n"
                f"Caption: {figure.figure_caption or 'N/A'}\n"
                f"Nearby paper context: {figure.surrounding_text or 'N/A'}\n"
                f"OCR text: {figure.ocr_text or 'N/A'}"
            )

            response = self.client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "file_id": uploaded_file.id},
                        ],
                    }
                ],
            )
            summary = response.output_text.strip()
            if summary:
                self.cache.set_json(cache_key, summary, ttl_seconds=self.cache_ttl_seconds)
            return summary
        except Exception as exc:  # pragma: no cover - external service fallback
            LOGGER.warning("OpenAI figure summarization failed for %s: %s", figure.image_path, exc)
            return figure.figure_summary


def build_figure_summarizer() -> FigureSummarizer:
    settings = get_settings()

    if settings.use_openai_vision_summaries and settings.openai_api_key and OpenAI is not None:
        LOGGER.info("Using OpenAI vision summaries with model %s", settings.openai_vision_model)
        return OpenAIFigureSummarizer()

    LOGGER.info("Using local figure summaries only")
    return FigureSummarizer()
