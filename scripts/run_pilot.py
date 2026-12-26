import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Run all pilot methods on both datasets.")
    parser.add_argument("--limit", type=int, help="Override the per-dataset example limit.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/pilot")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Example limit must be positive.")

    import yaml

    with (PROJECT_ROOT / "configs/experiments/pilot.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    env.setdefault("HF_HOME", str(PROJECT_ROOT / "hf_cache"))

    for dataset in config["datasets"]:
        for method in config["methods"]:
            output = output_dir / f"{dataset}_{method}.jsonl"
            if output.exists():
                print(f"[skip] {output} already exists")
                continue
            cmd = [
                sys.executable,
                "scripts/run_eval.py",
                "--dataset-config", f"configs/data/{dataset}.yaml",
                "--method-config", f"configs/methods/{method}.yaml",
                "--model-config", "configs/model/qa_model.yaml",
                "--seed", str(config.get("seed", 42)),
                "--output", str(output),
            ]
            if args.limit is not None:
                cmd.extend(["--limit", str(args.limit)])
            print(f"Running: {dataset} / {method}")
            subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, env=env)


if __name__ == "__main__":
    main()
