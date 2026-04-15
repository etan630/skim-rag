from transformers import AutoTokenizer


class TokenCounter:
    def __init__(self, tokenizer_name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))