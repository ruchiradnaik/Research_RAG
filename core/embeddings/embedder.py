from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

from config.settings import get_settings
from core.cache.redis_cache import RedisCache
from utils.helpers import normalize_text
from utils.logger import get_logger


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
LOGGER = get_logger(__name__)

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency fallback
    OpenAI = None


class TextEmbedder(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float] | None]:
        ...


class DeterministicTextEmbedder:
    def __init__(self, dimensions: int) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than 0")
        self.dimensions = dimensions

    def embed_texts(self, texts: Sequence[str]) -> list[list[float] | None]:
        return [self.embed_text(text) for text in texts]

    def embed_text(self, text: str) -> list[float] | None:
        normalized_text = normalize_text(text)
        if not normalized_text:
            return None

        vector = [0.0] * self.dimensions

        for token in TOKEN_RE.findall(normalized_text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 + (digest[5] / 255.0)
            vector[index] += sign * weight

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return None

        return [round(value / norm, 6) for value in vector]


class OpenAITextEmbedder:
    def __init__(self, api_key: str, model: str, dimensions: int) -> None:
        if OpenAI is None:
            raise RuntimeError("openai package is not installed")

        settings = get_settings()
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dimensions = dimensions
        self.cache = RedisCache()
        self.cache_ttl_seconds = settings.embedding_cache_ttl_seconds

    def embed_texts(self, texts: Sequence[str]) -> list[list[float] | None]:
        normalized_texts = [normalize_text(text) for text in texts]
        embeddings: list[list[float] | None] = [None for _ in texts]
        uncached_inputs: list[tuple[int, str, str]] = []

        for index, text in enumerate(normalized_texts):
            if not text:
                continue

            cache_key = self.cache.make_key(
                "embeddings:text",
                {
                    "model": self.model,
                    "dimensions": self.dimensions,
                    "text": text,
                },
            )
            cached_embedding = self.cache.get_json(cache_key)
            if cached_embedding is not None:
                embeddings[index] = cached_embedding
                continue

            uncached_inputs.append((index, text, cache_key))

        if not uncached_inputs:
            return embeddings

        response = self.client.embeddings.create(
            model=self.model,
            input=[text for _, text, _ in uncached_inputs],
            dimensions=self.dimensions,
        )

        for item, (source_index, _, cache_key) in zip(response.data, uncached_inputs):
            embeddings[source_index] = item.embedding
            self.cache.set_json(
                cache_key,
                item.embedding,
                ttl_seconds=self.cache_ttl_seconds,
            )
        return embeddings

    def embed_text(self, text: str) -> list[float] | None:
        return self.embed_texts([text])[0]


def build_text_embedder(dimensions: int) -> TextEmbedder:
    settings = get_settings()

    if settings.use_openai_embeddings and settings.openai_api_key and OpenAI is not None:
        LOGGER.info(
            "Using OpenAI embeddings model %s with %s dimensions",
            settings.openai_embedding_model,
            dimensions,
        )
        return OpenAITextEmbedder(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            dimensions=dimensions,
        )

    LOGGER.info("Using deterministic local embeddings fallback with %s dimensions", dimensions)
    return DeterministicTextEmbedder(dimensions)
