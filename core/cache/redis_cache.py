from __future__ import annotations

import hashlib
import json
from typing import Any

from redis import Redis

from config.settings import get_settings


class RedisCache:
    def __init__(self) -> None:
        settings = get_settings()
        self.enabled = settings.enable_cache
        self.client = (
            Redis.from_url(settings.redis_url, decode_responses=True)
            if self.enabled
            else None
        )

    def get_json(self, key: str) -> Any | None:
        if not self.client:
            return None

        try:
            value = self.client.get(key)
        except Exception:
            return None

        if value is None:
            return None

        return json.loads(value)

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        if not self.client:
            return

        payload = json.dumps(value)
        try:
            self.client.set(name=key, value=payload, ex=ttl_seconds)
        except Exception:
            return

    def make_key(self, namespace: str, payload: Any) -> str:
        raw_payload = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
        digest = hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()
        return f"{namespace}:{digest}"
