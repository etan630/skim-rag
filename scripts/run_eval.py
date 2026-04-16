import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import yaml

from src.data.loaders import load_triviaqa, load_hotpotqa
from src.data.preprocess import preprocess_examples
from src.compressors.identity import IdentityCompressor
from src.compressors.sentence_filter import SentenceFilterCompressor
from src.compressors.token_filter import LLMLingua2TokenCompressor
from src.compressors.hybrid import HybridCompressor
from src.qa.model import QAModel
from src.evaluation.runner import ExperimentRunner
from src.evaluation.token_count import TokenCounter
from src.utils.io import write_jsonl, ensure_dir
from src.utils.seed import set_seed


def build_compressor(method_cfg: dict):
    name = method_cfg["name"]
    llmlingua2_model = method_cfg.get(
        "llmlingua2_model_name",
        "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    )

    if name == "no_compression":
        return IdentityCompressor()

    if name == "sentence_only":
        return SentenceFilterCompressor(
            sentence_keep_ratio=method_cfg.get("sentence_keep_ratio", 0.3),
            reorder_sentences=method_cfg.get("reorder_sentences", False),
        )

    if name == "token_only":
        return LLMLingua2TokenCompressor(
            model_name=llmlingua2_model,
            keep_ratio=method_cfg.get("token_keep_ratio", 0.5),
            query_aware=method_cfg.get("query_aware_token_compression", False),
        )

    if name in {"hybrid", "hybrid_reorder", "hybrid_queryaware"}:
        return HybridCompressor(
            llmlingua2_model_name=llmlingua2_model,
            sentence_keep_ratio=method_cfg.get("sentence_keep_ratio", 0.3),
            token_keep_ratio=method_cfg.get("token_keep_ratio", 0.5),
            reorder_sentences=method_cfg.get("reorder_sentences", False),
            query_aware_token_compression=method_cfg.get("query_aware_token_compression", False),
        )

    raise ValueError(f"Unknown method: {name}")


def load_examples(dataset_name: str, limit: int):
    if dataset_name == "triviaqa":
        return preprocess_examples(load_triviaqa(limit=limit))
    if dataset_name == "hotpotqa":
        return preprocess_examples(load_hotpotqa(limit=limit))
    raise ValueError(f"Unknown dataset: {dataset_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--method-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)
    with open(args.method_config, "r", encoding="utf-8") as f:
        method_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    set_seed(42)
    examples = load_examples(dataset_cfg["name"], dataset_cfg.get("limit", 50))
    compressor = build_compressor(method_cfg)
    qa_model = QAModel(
        model_name=model_cfg.get("model_name", "google/flan-t5-base"),
        max_new_tokens=model_cfg.get("max_new_tokens", 32),
    )
    token_counter = TokenCounter(model_cfg.get("tokenizer_name", "google/flan-t5-base"))
    runner = ExperimentRunner(qa_model, token_counter)

    rows = runner.run_dataset(examples, compressor, method_cfg["name"])
    write_jsonl(rows, args.output)
    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()