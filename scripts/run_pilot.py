import os
import subprocess
import sys
from pathlib import Path

# Resolve project root relative to this script so paths are always correct
PROJECT_ROOT = Path(__file__).resolve().parent.parent

METHODS = [
    "no_compression",
    "sentence_only",
    "token_only",
    "hybrid",
    "hybrid_reorder",
    "hybrid_queryaware",
]
DATASETS = ["triviaqa", "hotpotqa"]


def main():
    (PROJECT_ROOT / "results" / "pilot").mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for method in METHODS:
            output = f"results/pilot/{dataset}_{method}.jsonl"
            output_path = PROJECT_ROOT / output
            if output_path.exists():
                print(f"[skip] {output} already exists")
                continue
            cmd = [
                sys.executable,           # use the active venv Python
                "scripts/run_eval.py",
                "--dataset-config", f"configs/data/{dataset}.yaml",
                "--method-config",  f"configs/methods/{method}.yaml",
                "--model-config",   "configs/model/qa_model.yaml",
                "--output",         output,
            ]
            hf_cache = PROJECT_ROOT / "hf_cache"
            hf_cache.mkdir(exist_ok=True)
            env = {
                **os.environ,
                "PYTHONPATH": str(PROJECT_ROOT),
                "HF_HOME": str(hf_cache),
            }
            print(f"Running: {dataset} / {method}")
            subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, env=env)


if __name__ == "__main__":
    main()
