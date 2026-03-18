from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RetrievalResult:
    source_type: str
    source_id: str
    document_id: str
    page_number: int
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
