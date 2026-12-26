from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

from src.qa.prompts import build_qa_prompt


class QAModel:
    def __init__(self, model_name: str = "google/flan-t5-base", max_new_tokens: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def answer(self, question: str, context: str) -> str:
        prompt = build_qa_prompt(question, context)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()