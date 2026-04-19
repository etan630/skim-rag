from __future__ import annotations

from src.data.schemas import QAExample


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def preprocess_example(example: QAExample) -> QAExample:
    example.question = normalize_whitespace(example.question)
    example.context = normalize_whitespace(example.context)
    example.answers = [normalize_whitespace(a) for a in example.answers if a]
    return example


def preprocess_examples(examples: list[QAExample]) -> list[QAExample]:
    return [preprocess_example(x) for x in examples]