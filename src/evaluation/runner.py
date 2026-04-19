from __future__ import annotations

from dataclasses import asdict

from src.evaluation.metrics import exact_match, max_f1_over_gold_answers
from src.evaluation.timing import now_ms


class ExperimentRunner:
    def __init__(self, qa_model, token_counter):
        self.qa_model = qa_model
        self.token_counter = token_counter

    def run_example(self, example, compressor, method_name: str) -> dict:
        orig_tokens = self.token_counter.count(example.context)

        t0 = now_ms()
        comp_out = compressor.compress(example.question, example.context)
        t1 = now_ms()

        compressed_context = comp_out["compressed_context"]
        meta = comp_out.get("metadata", {})
        compressed_tokens = self.token_counter.count(compressed_context)

        t2 = now_ms()
        prediction = self.qa_model.answer(example.question, compressed_context)
        t3 = now_ms()

        return {
            "example_id": example.id,
            "dataset": example.dataset,
            "question": example.question,
            "gold_answers": example.answers,
            "prediction": prediction,
            "method": method_name,
            "original_tokens": orig_tokens,
            "compressed_tokens": compressed_tokens,
            "compression_ratio": compressed_tokens / max(1, orig_tokens),
            "total_compression_time_ms": t1 - t0,
            "qa_inference_time_ms": t3 - t2,
            "end_to_end_time_ms": (t1 - t0) + (t3 - t2),
            "em": exact_match(prediction, example.answers),
            "f1": max_f1_over_gold_answers(prediction, example.answers),
            **meta,
        }

    def run_dataset(self, examples, compressor, method_name: str) -> list[dict]:
        try:
            from tqdm import tqdm
            it = tqdm(examples, desc=method_name, unit="ex")
        except ImportError:
            it = examples
        return [self.run_example(ex, compressor, method_name) for ex in it]