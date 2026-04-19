from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QAExample:
    id: str
    dataset: str
    question: str
    answers: list[str]
    context: str
    metadata: dict[str, Any] = field(default_factory=dict)