"""
Aggregate results from pilot or ablation runs into summary CSVs and plots.

Usage:
    python scripts/make_tables.py                    # pilot results
    python scripts/make_tables.py --source ablation  # ablation results
    python scripts/make_tables.py --source both      # everything
"""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src` is importable
# regardless of which directory the script is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from pathlib import Path

from src.utils.io import read_jsonl
from src.analysis.aggregate import aggregate_results
from src.analysis.tables import save_summary_table
from src.analysis.plots import (
    plot_f1_vs_compression,
    plot_ratio_sweep,
    plot_component_ablation,
    plot_compression_vs_f1_line,
    plot_compression_vs_latency_line,
    plot_f1_vs_latency_line,
)

def load_results(source_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(source_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=["pilot", "ablation", "both"],
        default="ablation",
        help="Which result directory to read from.",
    )
    args = parser.parse_args()

    out_dir = Path("results/final_tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    if args.source in ("pilot", "both"):
        sources.append(("pilot", Path("results/pilot")))
    if args.source in ("ablation", "both"):
        sources.append(("ablation", Path("results/ablation")))

    for tag, src_dir in sources:
        if not src_dir.exists():
            print(f"[skip] {src_dir} not found")
            continue

        rows = load_results(src_dir)
        if not rows:
            print(f"[skip] no .jsonl files in {src_dir}")
            continue

        df = aggregate_results(rows)

        csv_path = out_dir / f"{tag}_summary.csv"
        save_summary_table(df, str(csv_path))
        print(f"\n{'='*60}")
        print(f"Summary ({tag})")
        print(f"{'='*60}")
        print(df.to_string(index=False))

        # Core performance tradeoff plots: compression vs F1, compression vs latency, F1 vs latency
        plot_compression_vs_f1_line(df, str(out_dir / "compression_vs_f1.png"))
        plot_compression_vs_latency_line(df, str(out_dir / "compression_vs_latency.png"))
        plot_f1_vs_latency_line(df, str(out_dir / "f1_vs_latency.png"))

    print(f"\nAll outputs saved to {out_dir}/")


if __name__ == "__main__":
    main()
