import subprocess
from pathlib import Path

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
    Path("results/pilot").mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for method in METHODS:
            output = f"results/pilot/{dataset}_{method}.jsonl"
            cmd = [
                "python",
                "scripts/run_eval.py",
                "--dataset-config",
                f"configs/data/{dataset}.yaml",
                "--method-config",
                f"configs/methods/{method}.yaml",
                "--model-config",
                "configs/model/qa_model.yaml",
                "--output",
                output,
            ]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()