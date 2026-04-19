from __future__ import annotations

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from src.compressors.base import BaseCompressor
from src.compressors.utils import split_into_sentences, top_k_by_score, keep_ratio_to_k


class EmbeddingSentenceScorer:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def score_sentences(self, question: str, sentences: list[str]) -> list[float]:
        q_emb = self.model.encode([question], normalize_embeddings=True)
        s_embs = self.model.encode(sentences, normalize_embeddings=True)
        sims = cosine_similarity(q_emb, s_embs)[0]
        return sims.tolist()


class SentenceFilterCompressor(BaseCompressor):
    def __init__(self, sentence_keep_ratio: float = 0.3, reorder_sentences: bool = False):
        self.scorer = EmbeddingSentenceScorer()
        self.sentence_keep_ratio = sentence_keep_ratio
        self.reorder_sentences = reorder_sentences

    def compress(self, question: str, context: str) -> dict:
        sentences = split_into_sentences(context)
        if not sentences:
            return {
                "compressed_context": "",
                "metadata": {
                    "num_sentences_original": 0,
                    "num_sentences_retained": 0,
                    "sentence_keep_ratio": self.sentence_keep_ratio,
                    "reorder_sentences": self.reorder_sentences,
                    "query_aware_token_compression": False,
                },
            }

        scores = self.scorer.score_sentences(question, sentences)
        scored = [
            {"idx": i, "sentence": s, "score": sc}
            for i, (s, sc) in enumerate(zip(sentences, scores))
        ]
        k = keep_ratio_to_k(len(sentences), self.sentence_keep_ratio)
        kept = top_k_by_score(scored, k)

        if self.reorder_sentences:
            kept = sorted(kept, key=lambda x: x["score"], reverse=True)
        else:
            kept = sorted(kept, key=lambda x: x["idx"])

        compressed_context = " ".join(x["sentence"] for x in kept)
        return {
            "compressed_context": compressed_context,
            "metadata": {
                "num_sentences_original": len(sentences),
                "num_sentences_retained": len(kept),
                "sentence_keep_ratio": self.sentence_keep_ratio,
                "reorder_sentences": self.reorder_sentences,
                "query_aware_token_compression": False,
                "sentence_scores": scores,
            },
        }