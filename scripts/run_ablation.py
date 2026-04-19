"""
Ablation sweep for the SKIM hybrid compressor.

Studies three things:
  1. sentence_keep_ratio sweep  — how much sentence filtering helps
  2. token_keep_ratio sweep     — impact of token compression tightness
  3. component ablation         — sentence-only vs token-only vs hybrid
                                  vs hybrid+reorder vs hybrid+query-aware

All results go into results/ablation/ as .jsonl files, one per condition.
Run make_tables.py afterward to aggregate into a CSV and plots.

Usage:
    # Full sweep on both datasets (slow — use a GPU or run overnight)
    python scripts/run_ablation.py

    # Quick sanity-check on 20 TriviaQA examples
    python scripts/run_ablation.py --dataset triviaqa --limit 20 --quick
"""

import argparse
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

# Always resolve paths relative to the project root (the parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Sweep grids ──────────────────────────────────────────────────────────────

# Study 1: vary sentence_keep_ratio, fix token_keep_ratio
SENTENCE_RATIO_SWEEP = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
FIXED_TOKEN_RATIO = 0.5

# Study 2: vary token_keep_ratio, fix sentence_keep_ratio
TOKEN_RATIO_SWEEP = [0.2, 0.3, 0.5, 0.7, 1.0]
FIXED_SENTENCE_RATIO = 0.3

# Study 3: component ablation conditions (name -> config overrides)
COMPONENT_CONDITIONS = {
    "no_compression":       {"name": "no_compression"},
    "sentence_only_0.3":    {"name": "sentence_only",  "sentence_keep_ratio": 0.3},
    "token_only_0.5":       {"name": "token_only",     "token_keep_ratio": 0.5},
    "hybrid":               {"name": "hybrid",         "sentence_keep_ratio": 0.3, "token_keep_ratio": 0.5},
    "hybrid_reorder":       {"name": "hybrid_reorder", "sentence_keep_ratio": 0.3, "token_keep_ratio": 0.5, "reorder_sentences": True},
    "hybrid_queryaware":    {"name": "hybrid_queryaware", "sentence_keep_ratio": 0.3, "token_keep_ratio": 0.5,
                             "reorder_sentences": True, "query_aware_token_compression": True},
}

MODEL_CONFIG = "configs/model/qa_model.yaml"


# ── Helpers ──────────────────────────────────────────────────────────────────

def run_one(method_cfg: dict, dataset: str, limit: int, output_path: Path) -> None:
    """Write a temporary method YAML and call run_eval.py as a subprocess."""
    if output_path.exists():
        print(f"  [skip] {output_path.name} already exists")
        return

    dataset_cfg = {"name": dataset, "split": "validation", "limit": limit}

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, prefix="ablation_method_"
    ) as mf:
        yaml.dump(method_cfg, mf)
        method_path = mf.name

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, prefix="ablation_data_"
    ) as df:
        yaml.dump(dataset_cfg, df)
        data_path = df.name

    cmd = [
        sys.executable,                          # use the same venv Python
        "scripts/run_eval.py",
        "--dataset-config", data_path,
        "--method-config",  method_path,
        "--model-config",   MODEL_CONFIG,
        "--output",         str(output_path),
    ]
    # Inject PROJECT_ROOT into PYTHONPATH so `from src.x import y` works.
    # Also pin HF_HOME inside the project so we never inherit a broken path
    # (e.g. pointing at a scratch dir that doesn't exist on this node).
    hf_cache = PROJECT_ROOT / "hf_cache"
    hf_cache.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(PROJECT_ROOT),
        "HF_HOME": str(hf_cache),
    }
    print(f"  running: {output_path.name}")
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, env=env)

    Path(method_path).unlink(missing_ok=True)
    Path(data_path).unlink(missing_ok=True)


def build_hybrid_cfg(
    sentence_keep_ratio: float,
    token_keep_ratio: float,
    reorder: bool = False,
    query_aware: bool = False,
) -> dict:
    return {
        "name": "hybrid_queryaware" if query_aware else ("hybrid_reorder" if reorder else "hybrid"),
        "sentence_keep_ratio": sentence_keep_ratio,
        "token_keep_ratio": token_keep_ratio,
        "reorder_sentences": reorder,
        "query_aware_token_compression": query_aware,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run SKIM ablation sweeps.")
    parser.add_argument(
        "--dataset",
        choices=["triviaqa", "hotpotqa", "both"],
        default="both",
        help="Which dataset(s) to evaluate on.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Number of examples per dataset (default 200; use --quick for 20).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Shortcut: run only 20 examples for a fast sanity-check.",
    )
    parser.add_argument(
        "--study",
        choices=["sentence_ratio", "token_ratio", "components", "all"],
        default="all",
        help="Which ablation study to run.",
    )
    args = parser.parse_args()

    limit = 20 if args.quick else args.limit
    datasets = ["triviaqa", "hotpotqa"] if args.dataset == "both" else [args.dataset]

    out_root = Path("results/ablation")
    out_root.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}  |  limit={limit}")
        print(f"{'='*60}")

        # ── Study 1: sentence_keep_ratio sweep ───────────────────────────
        if args.study in ("sentence_ratio", "all"):
            print("\n[Study 1] sentence_keep_ratio sweep")
            for sr in SENTENCE_RATIO_SWEEP:
                tag = f"sent_ratio_{sr:.2f}".replace(".", "p")
                out = out_root / f"{dataset}_{tag}.jsonl"
                cfg = build_hybrid_cfg(
                    sentence_keep_ratio=sr,
                    token_keep_ratio=FIXED_TOKEN_RATIO,
                )
                run_one(cfg, dataset, limit, out)

        # ── Study 2: token_keep_ratio sweep ──────────────────────────────
        if args.study in ("token_ratio", "all"):
            print("\n[Study 2] token_keep_ratio sweep")
            for tr in TOKEN_RATIO_SWEEP:
                tag = f"tok_ratio_{tr:.2f}".replace(".", "p")
                out = out_root / f"{dataset}_{tag}.jsonl"
                cfg = build_hybrid_cfg(
                    sentence_keep_ratio=FIXED_SENTENCE_RATIO,
                    token_keep_ratio=tr,
                )
                run_one(cfg, dataset, limit, out)

        # ── Study 3: component ablation ───────────────────────────────────
        if args.study in ("components", "all"):
            print("\n[Study 3] component ablation")
            for cond_name, cfg in COMPONENT_CONDITIONS.items():
                out = out_root / f"{dataset}_{cond_name}.jsonl"
                run_one(cfg, dataset, limit, out)

    print("\nAll ablation runs complete.")
    print(f"Results saved to: {out_root}/")
    print("Run `python scripts/make_tables.py --source ablation` to aggregate.")


if __name__ == "__main__":
    main()
