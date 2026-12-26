from __future__ import annotations

import re

from src.compressors.base import BaseCompressor


class LLMLingua2TokenCompressor(BaseCompressor):
    """
    Token-level compressor using LLMLingua-2.

    LLMLingua-2 is a task-agnostic token-level compressor that uses a small
    token classification model (BERT-based) to retain the most informative
    tokens. It is ~3-6x faster than entropy-based methods (LLMLingua-1).

    Model options:
      - "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"  (default, ~180M)
      - "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"             (larger, higher quality)

    Args:
        model_name: HuggingFace model identifier for the LLMLingua-2 classifier.
        keep_ratio: Fraction of tokens to keep (e.g. 0.5 = 50% compression).
        query_aware: If True, preserve matching question terms in the context.
        force_tokens: Tokens that are always preserved (default: newlines & question marks).
        device: "cpu", "cuda", or "mps". If None, auto-detected.
    """

    def __init__(
        self,
        model_name: str = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
        keep_ratio: float = 0.5,
        query_aware: bool = False,
        force_tokens: list[str] | None = None,
        device: str | None = None,
    ):
        if not 0 < keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        self.keep_ratio = keep_ratio
        self.query_aware = query_aware
        self.force_tokens = force_tokens if force_tokens is not None else ["\n", "?"]
        self._model_name = model_name
        self._device = device
        self._compressor = None  # lazy-load so import errors surface at runtime

    @staticmethod
    def _resolve_device(requested: str | None) -> str:
        """Return the best available device, never crashing on a CUDA-less machine."""
        if requested is not None:
            return requested
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load(self):
        if self._compressor is not None:
            return
        try:
            from llmlingua import PromptCompressor
        except ImportError as e:
            raise ImportError(
                "llmlingua is not installed. Run: pip install llmlingua"
            ) from e

        device = self._resolve_device(self._device)
        self._compressor = PromptCompressor(
            self._model_name,
            use_llmlingua2=True,
            device_map=device,
        )

    def _do_compress(self, context: str, question: str | None) -> str:
        if not context.strip() or self.keep_ratio == 1:
            return context
        self._load()

        force_tokens = list(self.force_tokens)
        if self.query_aware and question:
            # LLMLingua-2 ignores the question/condition_in_question arguments.
            # Reserve overlapping question terms as a lightweight query-aware heuristic.
            question_terms = {word.casefold() for word in re.findall(r"\w+", question) if len(word) > 2}
            matching = (
                word for word in re.findall(r"\w+", context)
                if word.casefold() in question_terms
            )
            force_tokens = list(dict.fromkeys([*force_tokens, *matching]))[:100]

        compress_kwargs = dict(
            rate=self.keep_ratio,
            force_tokens=force_tokens,
            # Split on sentence-ending tokens so LLMLingua-2 makes local decisions
            chunk_end_tokens=[".", "\n"],
        )

        result = self._compressor.compress_prompt(context, **compress_kwargs)

        return result["compressed_prompt"]

    def compress(self, question: str, context: str) -> dict:
        compressed = self._do_compress(context, question if self.query_aware else None)
        return {
            "compressed_context": compressed,
            "metadata": {
                "num_sentences_original": None,
                "num_sentences_retained": None,
                "sentence_keep_ratio": None,
                "reorder_sentences": False,
                "query_aware_token_compression": self.query_aware,
                "token_keep_ratio": self.keep_ratio,
                "llmlingua2_model": self._model_name,
            },
        }


# ---------------------------------------------------------------------------
# Keep the old name around as a fallback alias so nothing breaks if any
# script still references SimpleTokenFilterCompressor.
# ---------------------------------------------------------------------------
class SimpleTokenFilterCompressor(BaseCompressor):
    """
    Word-truncation fallback — used only when llmlingua is unavailable.
    Prefer LLMLingua2TokenCompressor for real experiments.
    """

    def __init__(self, keep_ratio: float = 0.5):
        self.keep_ratio = keep_ratio

    def _truncate_words(self, text: str) -> str:
        words = text.split()
        k = max(1, int(len(words) * self.keep_ratio))
        return " ".join(words[:k])

    def compress(self, question: str, context: str) -> dict:
        compressed = self._truncate_words(context)
        return {
            "compressed_context": compressed,
            "metadata": {
                "num_sentences_original": None,
                "num_sentences_retained": None,
                "sentence_keep_ratio": None,
                "reorder_sentences": False,
                "query_aware_token_compression": False,
                "token_keep_ratio": self.keep_ratio,
            },
        }
