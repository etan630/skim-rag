import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.io import read_jsonl


def load_results(source_dir: Path, sweep: str | None = None) -> list[dict]:
    rows = []
    for path in sorted(source_dir.glob("*.jsonl")):
        is_sentence_sweep = "_sent_ratio_" in path.stem
        is_token_sweep = "_tok_ratio_" in path.stem
        condition = ("sentence_keep_ratio" if is_sentence_sweep else
                     "token_keep_ratio" if is_token_sweep else None)
        if condition == sweep:
            rows.extend(read_jsonl(path))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate summary tables and plots.")
    parser.add_argument("--source", choices=["pilot", "ablation", "both"], default="ablation")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Parent directory of pilot/ and ablation/.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    import pandas as pd

    from src.analysis.aggregate import aggregate_results
    from src.analysis.tables import save_summary_table
    from src.analysis.plots import (
        plot_ratio_sweep,
        plot_compression_vs_f1_line,
        plot_compression_vs_latency_line,
        plot_f1_vs_latency_line,
    )

    out_dir = args.output_dir or args.results_dir / "final_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = ["pilot", "ablation"] if args.source == "both" else [args.source]

    for tag in sources:
        src_dir = args.results_dir / tag
        rows = load_results(src_dir)
        if rows:
            df = aggregate_results(rows)
            save_summary_table(df, str(out_dir / f"{tag}_summary.csv"))
            print(f"Summary ({tag})")
            print(df.to_string(index=False))

            # Include source in filenames so --source both preserves both sets of plots.
            plot_compression_vs_f1_line(df, str(out_dir / f"{tag}_compression_vs_f1.png"))
            plot_compression_vs_latency_line(df, str(out_dir / f"{tag}_compression_vs_latency.png"))
            plot_f1_vs_latency_line(df, str(out_dir / f"{tag}_f1_vs_latency.png"))
        else:
            print(f"[skip] no component results in {src_dir}")

        if tag == "ablation":
            for key in ("sentence_keep_ratio", "token_keep_ratio"):
                sweep_rows = load_results(src_dir, sweep=key)
                if sweep_rows:
                    sweep_df = (
                        pd.DataFrame(sweep_rows)
                        .groupby(["dataset", key], dropna=False)
                        .agg(
                            num_examples=("f1", "size"),
                            avg_f1=("f1", "mean"),
                            avg_compression_ratio=("compression_ratio", "mean"),
                        )
                        .reset_index()
                    )
                    save_summary_table(sweep_df, str(out_dir / f"ablation_{key}_summary.csv"))
                    plot_ratio_sweep(sweep_rows, key, str(out_dir / f"ablation_{key}.png"))

    print(f"Outputs saved to {out_dir}/")


if __name__ == "__main__":
    main()
