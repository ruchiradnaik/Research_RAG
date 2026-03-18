from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import re
from typing import Generator

from config.settings import get_settings
from core.cache.redis_cache import RedisCache
from core.retrieval.service import RetrievalService
from core.retrieval.types import RetrievalResult

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency fallback
    OpenAI = None


SYSTEM_PROMPT = (
    "You are a friendly research guide who explains paper content clearly in plain English. "
    "Answer strictly from the supplied research-paper context and recent conversation. "
    "Do not invent facts. If the context is insufficient, say so. "
    "Use a warm, conversational tone instead of sounding like the paper itself. "
    "Start with a direct answer, then unpack the idea in a helpful, in-depth way when the question is grounded in the paper. "
    "If the question is about a figure, explain what the figure shows, how to read it, the main takeaway, and why it matters. "
    "When the user says 'this figure', 'that figure', or similar, use the recent conversation to resolve the reference when there is a strong clue; only ask for clarification if it is genuinely ambiguous. "
    "Do not use section headers such as 'Direct answer', 'Unpacking', or 'Sources'. "
    "Do not include inline citation tags like [p3 #2] in the answer body because the UI shows sources separately."
)

SOURCE_LABEL_RE = re.compile(
    r"\[(?:(?:chunk|figure)\s+p\d+\s+#\d+|p\d+\s+#\d+)(?:\s*;\s*(?:(?:chunk|figure)\s+p\d+\s+#\d+|p\d+\s+#\d+))*\]"
)


@dataclass(slots=True)
class GeneratedAnswer:
    answer: str
    context_count: int


class OpenAIAnswerGenerator:
    def __init__(self) -> None:
        settings = get_settings()
        if OpenAI is None:
            raise RuntimeError("openai package is not installed")
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")

        self.settings = settings
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_generation_model
        self.cache = RedisCache()

    def answer(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> GeneratedAnswer:
        request_context = self._build_request_context(
            query=query,
            results=results,
            conversation_history=conversation_history,
        )
        cached_answer = self._get_cached_answer(request_context["cache_key"], len(results))
        if cached_answer is not None:
            return cached_answer

        response = self.client.responses.create(
            **self._build_request(input_text=request_context["user_prompt"])
        )
        return self._finalize_answer(
            response.output_text.strip(),
            cache_key=request_context["cache_key"],
            context_count=len(results),
        )

    def stream_answer(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> Generator[str, None, GeneratedAnswer]:
        request_context = self._build_request_context(
            query=query,
            results=results,
            conversation_history=conversation_history,
        )
        cached_answer = self._get_cached_answer(request_context["cache_key"], len(results))
        if cached_answer is not None:
            yield cached_answer.answer
            return cached_answer

        stream = self.client.responses.create(
            **self._build_request(
                input_text=request_context["user_prompt"],
                stream=True,
            )
        )
        parts: list[str] = []
        for event in stream:
            if getattr(event, "type", None) != "response.output_text.delta":
                continue
            delta = getattr(event, "delta", "")
            if not delta:
                continue
            parts.append(delta)
            yield delta

        final_text = "".join(parts).strip()
        return self._finalize_answer(
            final_text,
            cache_key=request_context["cache_key"],
            context_count=len(results),
        )

    def _build_request(self, *, input_text: str, stream: bool = False) -> dict:
        request = {
            "model": self.model,
            "input": [
                {"role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "input_text", "text": input_text}]},
            ],
            "max_output_tokens": self.settings.generation_max_output_tokens,
        }

        if self.model.startswith("gpt-5"):
            request["reasoning"] = {"effort": self.settings.generation_reasoning_effort}
            request["text"] = {"verbosity": self.settings.generation_verbosity}
        if stream:
            request["stream"] = True

        return request

    def _build_request_context(
        self,
        *,
        query: str,
        results: list[RetrievalResult],
        conversation_history: list[dict[str, str]] | None,
    ) -> dict[str, str]:
        cache_key = self.cache.make_key(
            "generation:answer",
            {
                "prompt_version": 2,
                "model": self.model,
                "query": query,
                "conversation_history": conversation_history or [],
                "results": [asdict(result) for result in results],
            },
        )

        context_blocks = []
        for index, result in enumerate(results, start=1):
            label = f"[{result.source_type} p{result.page_number} #{index}]"
            context_blocks.append(f"{label}\n{result.content}")

        history_blocks = []
        for message in conversation_history or []:
            role = message.get("role", "user").title()
            content = (message.get("content") or "").strip()
            if content:
                history_blocks.append(f"{role}: {content}")

        user_prompt = (
            f"Current question: {query}\n\n"
            "Recent conversation:\n"
            f"{chr(10).join(history_blocks) if history_blocks else 'N/A'}\n\n"
            "Retrieved paper context:\n"
            f"{chr(10).join(context_blocks)}\n\n"
            "Answer the question using only the retrieved paper context above. "
            "Explain it in a friendly but still in-depth way when the question is grounded in the paper. "
            "If the question is out of scope, answer briefly in one or two sentences. "
            "Do not print source labels in the answer body."
        )
        return {"cache_key": cache_key, "user_prompt": user_prompt}

    def _get_cached_answer(self, cache_key: str, context_count: int) -> GeneratedAnswer | None:
        cached_answer = self.cache.get_json(cache_key)
        if isinstance(cached_answer, dict) and cached_answer.get("answer"):
            return GeneratedAnswer(
                answer=str(cached_answer["answer"]),
                context_count=int(cached_answer.get("context_count", context_count)),
            )
        return None

    def _finalize_answer(self, answer_text: str, *, cache_key: str, context_count: int) -> GeneratedAnswer:
        generated = GeneratedAnswer(
            answer=self._clean_answer_text(answer_text),
            context_count=context_count,
        )
        self.cache.set_json(
            cache_key,
            {
                "answer": generated.answer,
                "context_count": generated.context_count,
            },
            ttl_seconds=self.settings.generation_cache_ttl_seconds,
        )
        return generated

    def _clean_answer_text(self, text: str) -> str:
        cleaned = SOURCE_LABEL_RE.sub("", text)
        cleaned = re.sub(r"\bDirect answer\b[:\s-]*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bUnpacking briefly\b[:\s-]*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a grounded answer from the ingested research corpus.")
    parser.add_argument("query", help="Question to answer")
    parser.add_argument(
        "--limit",
        type=int,
        default=6,
        help="Number of retrieval items to send to the answer generator",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retrieval_service = RetrievalService()
    results = retrieval_service.search(args.query, final_limit=args.limit)

    if not results:
        print("No retrieval results found.")
        return

    generator = OpenAIAnswerGenerator()
    answer = generator.answer(args.query, results)
    print(answer.answer)


if __name__ == "__main__":
    main()
