"""
Paper-quality plots for SKIM experiment results.

Functions
---------
plot_f1_vs_compression      Scatter: compression ratio vs F1, one point per (dataset, method).
plot_ratio_sweep            Line chart: F1 & compression ratio as a hyperparameter varies.
plot_component_ablation     Grouped bar chart: EM and F1 by component condition and dataset.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from src.utils.io import ensure_dir

# Consistent colour palette for datasets
DATASET_COLORS = {
    "triviaqa": "#2196F3",   # blue
    "hotpotqa": "#FF9800",   # orange
}
MARKER_STYLES = {
    "triviaqa": "o",
    "hotpotqa": "s",
}

# Method display names (prettify for paper figures)
METHOD_LABELS = {
    "no_compression":   "No compression",
    "sentence_only":    "Sentence only",
    "sentence_only_0.3": "Sentence only",
    "token_only":       "Token only (LLMLingua-2)",
    "token_only_0.5":   "Token only (LLMLingua-2)",
    "hybrid":           "SKIM (hybrid)",
    "hybrid_reorder":   "SKIM + reorder",
    "hybrid_queryaware":"SKIM + reorder + QA",
}


def _ensure(path: str) -> None:
    ensure_dir(path.rsplit("/", 1)[0] if "/" in path else ".")


# ── 1. F1 vs compression ratio scatter ───────────────────────────────────────

def plot_f1_vs_compression(df: pd.DataFrame, out_path: str) -> None:
    """
    Scatter plot of avg_compression_ratio (x) vs avg_f1 (y).
    Each (dataset, method) pair is one point; datasets are different colours.
    Pareto-better region is top-left (high F1, low ratio).
    """
    _ensure(out_path)
    fig, ax = plt.subplots(figsize=(8, 5))

    datasets = df["dataset"].unique() if "dataset" in df.columns else ["all"]

    for ds in datasets:
        sub = df[df["dataset"] == ds] if "dataset" in df.columns else df
        color  = DATASET_COLORS.get(ds, "#444444")
        marker = MARKER_STYLES.get(ds, "^")
        ax.scatter(
            sub["avg_compression_ratio"],
            sub["avg_f1"],
            c=color, marker=marker, s=80, label=ds, zorder=3,
        )
        for _, row in sub.iterrows():
            label = METHOD_LABELS.get(row["method"], row["method"])
            ax.annotate(
                label,
                (row["avg_compression_ratio"], row["avg_f1"]),
                textcoords="offset points", xytext=(6, 3),
                fontsize=7, color=color,
            )

    ax.set_xlabel("Average Compression Ratio  (lower = more compressed)", fontsize=11)
    ax.set_ylabel("Average F1", fontsize=11)
    ax.set_title("F1 vs Compression Ratio by Method", fontsize=12)
    ax.legend(title="Dataset", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── 2. Ratio sweep line charts ────────────────────────────────────────────────

def plot_ratio_sweep(
    rows: list[dict],
    sweep_key: str,
    out_path: str,
) -> None:
    """
    Line chart showing how F1 and compression_ratio change as a single
    hyperparameter (sentence_keep_ratio or token_keep_ratio) is swept,
    with one line per dataset.

    Only rows where ``sweep_key`` is a numeric field are included.
    """
    _ensure(out_path)

    df = pd.DataFrame(rows)
    if sweep_key not in df.columns:
        print(f"[plot_ratio_sweep] key '{sweep_key}' not found in rows — skipping.")
        return

    df[sweep_key] = pd.to_numeric(df[sweep_key], errors="coerce")
    df = df.dropna(subset=[sweep_key])

    if df.empty:
        print(f"[plot_ratio_sweep] no numeric rows for '{sweep_key}' — skipping.")
        return

    grouped = (
        df.groupby(["dataset", sweep_key], dropna=False)
        .agg(avg_f1=("f1", "mean"), avg_compression_ratio=("compression_ratio", "mean"))
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    pretty_key = sweep_key.replace("_", " ").title()

    for ds, color in DATASET_COLORS.items():
        sub = grouped[grouped["dataset"] == ds].sort_values(sweep_key)
        if sub.empty:
            continue
        axes[0].plot(sub[sweep_key], sub["avg_f1"],       marker="o", label=ds, color=color)
        axes[1].plot(sub[sweep_key], sub["avg_compression_ratio"], marker="s", label=ds, color=color)

    for ax, ylabel in zip(axes, ["Average F1", "Average Compression Ratio"]):
        ax.set_xlabel(pretty_key, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    axes[0].set_title(f"F1 vs {pretty_key}", fontsize=12)
    axes[1].set_title(f"Compression Ratio vs {pretty_key}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── 3. Component ablation bar chart ──────────────────────────────────────────

# Fixed order for the component ablation figure
COMPONENT_ORDER = [
    "no_compression",
    "sentence_only_0.3",
    "token_only_0.5",
    "hybrid",
    "hybrid_reorder",
    "hybrid_queryaware",
]


def plot_component_ablation(df: pd.DataFrame, out_path: str) -> None:
    """
    Grouped bar chart: EM (hatched) and F1 (solid) side by side,
    grouped by component condition, with separate bars per dataset.
    """
    _ensure(out_path)

    # Filter to component conditions only
    present = [m for m in COMPONENT_ORDER if m in df["method"].values]
    if not present:
        # Fall back to whatever methods exist
        present = list(df["method"].unique())

    df_plot = df[df["method"].isin(present)].copy()
    df_plot["method"] = pd.Categorical(df_plot["method"], categories=present, ordered=True)
    df_plot = df_plot.sort_values("method")

    datasets = [d for d in DATASET_COLORS if d in df_plot["dataset"].values]
    n_methods = len(present)
    n_ds = len(datasets)
    width = 0.35 / n_ds
    x = range(n_methods)

    fig, ax = plt.subplots(figsize=(max(10, n_methods * 1.8), 5))

    for di, ds in enumerate(datasets):
        sub = df_plot[df_plot["dataset"] == ds].set_index("method")
        offsets_em = [i - width * n_ds / 2 + di * width for i in x]
        offsets_f1 = [o + width * n_ds for o in offsets_em]
        color = DATASET_COLORS[ds]

        em_vals = [sub.loc[m, "avg_em"] if m in sub.index else 0 for m in present]
        f1_vals = [sub.loc[m, "avg_f1"] if m in sub.index else 0 for m in present]

        ax.bar(offsets_em, em_vals, width=width * 0.9, color=color, alpha=0.6,
               hatch="//", label=f"{ds} EM")
        ax.bar(offsets_f1, f1_vals, width=width * 0.9, color=color, alpha=0.9,
               label=f"{ds} F1")

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [METHOD_LABELS.get(m, m) for m in present],
        rotation=20, ha="right", fontsize=9,
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Component Ablation: EM (hatched) and F1 (solid)", fontsize=12)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")
