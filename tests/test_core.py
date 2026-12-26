import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from scripts.make_tables import load_results
from scripts.run_eval import build_compressor
from src.compressors.token_filter import LLMLingua2TokenCompressor
from src.data.preprocess import preprocess_example
from src.data.schemas import QAExample
from src.evaluation.metrics import exact_match, max_f1_over_gold_answers
from src.evaluation.runner import ExperimentRunner
from src.qa.prompts import build_qa_prompt
from src.utils.io import read_jsonl, write_jsonl


class CoreTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(exact_match("The Eiffel Tower!", ["Eiffel Tower"]), 1)
        self.assertAlmostEqual(max_f1_over_gold_answers("Eiffel", ["Eiffel Tower"]), 2 / 3)
        self.assertEqual(max_f1_over_gold_answers("unknown", []), 0)

    def test_prompt_keeps_question_before_long_context(self):
        prompt = build_qa_prompt("Where?", "context " * 1000)
        self.assertLess(prompt.index("Where?"), prompt.index("Context:"))

    def test_baseline_pipeline(self):
        example = preprocess_example(QAExample("1", "hotpotqa", " Where? ", ["Paris"], "In   Paris"))
        model = Mock()
        model.answer.return_value = "Paris"
        counter = Mock()
        counter.count.side_effect = lambda text: len(text.split())
        runner = ExperimentRunner(model, counter)
        row = runner.run_example(example, build_compressor({"name": "no_compression"}), "no_compression")
        self.assertEqual(row["em"], 1)
        self.assertEqual(row["f1"], 1)
        self.assertEqual(row["compression_ratio"], 1)
        model.answer.assert_called_once_with("Where?", "In Paris")

    def test_full_keep_ratio_and_empty_context(self):
        compressor = LLMLingua2TokenCompressor(keep_ratio=1)
        self.assertEqual(compressor.compress("Q", "Original text")["compressed_context"], "Original text")
        self.assertIsNone(compressor._compressor)
        compressor = LLMLingua2TokenCompressor()
        self.assertEqual(compressor.compress("Q", "")["compressed_context"], "")
        self.assertIsNone(compressor._compressor)

    def test_query_aware_preserves_question_terms(self):
        compressor = LLMLingua2TokenCompressor(query_aware=True)
        compressor._compressor = Mock()
        compressor._compressor.compress_prompt.return_value = {"compressed_prompt": "Paris"}
        compressor.compress("Where is Paris?", "Paris is in France.")
        args, kwargs = compressor._compressor.compress_prompt.call_args
        self.assertEqual(args, ("Paris is in France.",))
        self.assertIn("Paris", kwargs["force_tokens"])
        self.assertNotIn("question", kwargs)
        self.assertEqual(kwargs["rate"], 0.5)

    def test_failed_result_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.jsonl"
            write_jsonl([{"ok": True}], out)
            with self.assertRaises(TypeError):
                write_jsonl([{"not_serializable": object()}], out)
            self.assertEqual(read_jsonl(out), [{"ok": True}])
            self.assertEqual(list(Path(tmp).iterdir()), [out])

    def test_result_sweeps_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for filename, row in [
                ("hotpotqa_hybrid.jsonl", {"method": "hybrid"}),
                ("hotpotqa_sent_ratio_0p10.jsonl", {"sentence_keep_ratio": 0.1}),
                ("hotpotqa_tok_ratio_0p20.jsonl", {"token_keep_ratio": 0.2}),
            ]:
                write_jsonl([row], out / filename)
                self.assertEqual(read_jsonl(out / filename), [row])
            self.assertEqual(load_results(out), [{"method": "hybrid"}])
            self.assertEqual(load_results(out, "sentence_keep_ratio"), [{"sentence_keep_ratio": 0.1}])
            self.assertEqual(load_results(out, "token_keep_ratio"), [{"token_keep_ratio": 0.2}])


if __name__ == "__main__":
    unittest.main()
