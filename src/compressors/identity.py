from src.compressors.base import BaseCompressor


class IdentityCompressor(BaseCompressor):
    def compress(self, question: str, context: str) -> dict:
        return {
            "compressed_context": context,
            "metadata": {
                "num_sentences_original": None,
                "num_sentences_retained": None,
                "sentence_keep_ratio": None,
                "reorder_sentences": False,
                "query_aware_token_compression": False,
            },
        }