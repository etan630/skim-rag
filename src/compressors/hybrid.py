from __future__ import annotations

from src.compressors.base import BaseCompressor
from src.compressors.sentence_filter import EmbeddingSentenceScorer
from src.compressors.token_filter import LLMLingua2TokenCompressor
from src.compressors.utils import split_into_sentences, top_k_by_score, keep_ratio_to_k


class HybridCompressor(BaseCompressor):
    """
    Two-pass hybrid compressor (SKIM):

      Pass 1 — Sentence filtering (CPC-style)
        Score each sentence by cosine similarity to the question embedding
        using a sentence-transformer encoder, then keep the top-k sentences.

      Optional reorder step
        Sort retained sentences by relevance score (highest first) rather than
        original document order.  Ablation: reorder_sentences=True/False.

      Pass 2 — Token-level compression (LLMLingua-2)
        Apply LLMLingua-2 to the already-filtered context.  Because far fewer
        tokens reach this stage the model runs much faster, and the finer
        granularity lets us squeeze out additional compression.
        Ablation: query_aware_token_compression=True/False.

    Args:
        sentence_model_name: Sentence-transformer checkpoint used for Pass 1.
        llmlingua2_model_name: LLMLingua-2 checkpoint used for Pass 2.
        sentence_keep_ratio: Fraction of sentences to retain in Pass 1.
        token_keep_ratio: Fraction of tokens to retain in Pass 2.
        reorder_sentences: Whether to sort retained sentences by relevance.
        query_aware_token_compression: Whether to preserve matching question terms in Pass 2.
        device: Device for the LLMLingua-2 model ("cpu"/"cuda"/"mps"/None).
    """

    def __init__(
        self,
        sentence_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        llmlingua2_model_name: str = (
            "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
        ),
        sentence_keep_ratio: float = 0.3,
        token_keep_ratio: float = 0.5,
        reorder_sentences: bool = False,
        query_aware_token_compression: bool = False,
        device: str | None = None,
    ):
        self.sentence_scorer = EmbeddingSentenceScorer(model_name=sentence_model_name)
        self.sentence_keep_ratio = sentence_keep_ratio
        self.reorder_sentences = reorder_sentences
        self.query_aware_token_compression = query_aware_token_compression
        self.token_compressor = LLMLingua2TokenCompressor(
            model_name=llmlingua2_model_name,
            keep_ratio=token_keep_ratio,
            query_aware=query_aware_token_compression,
            device=device,
        )

    def compress(self, question: str, context: str) -> dict:
        # ── Pass 1: sentence filtering ──────────────────────────────────────
        sentences = split_into_sentences(context)
        if not sentences:
            return {
                "compressed_context": "",
                "metadata": {
                    "num_sentences_original": 0,
                    "num_sentences_retained": 0,
                    "sentence_keep_ratio": self.sentence_keep_ratio,
                    "reorder_sentences": self.reorder_sentences,
                    "query_aware_token_compression": self.query_aware_token_compression,
                    "token_keep_ratio": self.token_compressor.keep_ratio,
                },
            }

        scores = self.sentence_scorer.score_sentences(question, sentences)
        scored = [
            {"idx": i, "sentence": s, "score": sc}
            for i, (s, sc) in enumerate(zip(sentences, scores))
        ]

        k = keep_ratio_to_k(len(sentences), self.sentence_keep_ratio)
        kept = top_k_by_score(scored, k)

        # ── Optional reorder ─────────────────────────────────────────────────
        if self.reorder_sentences:
            kept = sorted(kept, key=lambda x: x["score"], reverse=True)
        else:
            kept = sorted(kept, key=lambda x: x["idx"])

        stage1_context = " ".join(x["sentence"] for x in kept)

        # ── Pass 2: token-level compression ─────────────────────────────────
        token_result = self.token_compressor.compress(question, stage1_context)
        final_context = token_result["compressed_context"]

        return {
            "compressed_context": final_context,
            "metadata": {
                "num_sentences_original": len(sentences),
                "num_sentences_retained": len(kept),
                "sentence_keep_ratio": self.sentence_keep_ratio,
                "reorder_sentences": self.reorder_sentences,
                "query_aware_token_compression": self.query_aware_token_compression,
                "token_keep_ratio": self.token_compressor.keep_ratio,
                "sentence_scores": scores,
            },
        }
