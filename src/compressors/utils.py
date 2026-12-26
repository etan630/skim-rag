from __future__ import annotations

import math
import nltk


def split_into_sentences(text: str) -> list[str]:
    if not text.strip():
        return []
    try:
        return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
    except LookupError as exc:
        raise RuntimeError("Install NLTK sentence data: python -m nltk.downloader punkt_tab") from exc


def top_k_by_score(items: list[dict], k: int) -> list[dict]:
    return sorted(items, key=lambda x: x["score"], reverse=True)[:k]


def keep_ratio_to_k(n_items: int, keep_ratio: float) -> int:
    return max(1, math.ceil(n_items * keep_ratio))