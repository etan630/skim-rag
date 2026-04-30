"""
Paper-quality plots for SKIM experiment results.

Functions
---------
plot_f1_vs_compression          Scatter: compression ratio vs F1, one point per (dataset, method).
plot_ratio_sweep                Line chart: F1 & compression ratio as a hyperparameter varies.
plot_component_ablation         Grouped bar chart: EM and F1 by component condition and dataset.
plot_hypothesis_1_comparison    4 scatter plots: hybrid vs sentence_only vs token_only.
plot_hypothesis_2_comparison    4 scatter plots: hybrid vs hybrid_reorder.
plot_hypothesis_3_comparison    4 scatter plots: hybrid_reorder vs hybrid_queryaware.
plot_all_models_comparison      Bar charts: latency and F1 across all models.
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

# Method color palette for hypothesis comparisons
METHOD_COLORS = {
    "no_compression":       "#666666",  # gray
    "sentence_only":        "#E91E63",  # pink
    "sentence_only_0.3":    "#E91E63",  # pink
    "token_only":           "#00BCD4",  # cyan
    "token_only_0.5":       "#00BCD4",  # cyan
    "hybrid":               "#4CAF50",  # green
    "hybrid_reorder":       "#FFC107",  # amber
    "hybrid_queryaware":    "#9C27B0",  # purple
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


# ── 4. Hypothesis 1: Hybrid vs Sentence-only vs Token-only ──────────────────

def plot_hypothesis_1_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Hypothesis 1: Hybrid (query-aware sentence + token) does better than either alone.
    
    4 scatter plots (one per dataset-metric pair):
      - triviaqa: F1 vs compression
      - triviaqa: latency vs compression
      - hotpotqa: F1 vs compression
      - hotpotqa: latency vs compression
    
    Models: sentence_only, token_only, hybrid
    """
    _ensure(out_dir)
    models_to_plot = ["sentence_only", "token_only", "hybrid"]
    df_filtered = df[df["method"].isin(models_to_plot)].copy()
    
    if df_filtered.empty:
        print("[plot_hypothesis_1_comparison] No data found for the specified models.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    
    for ds in datasets:
        sub = df_filtered[df_filtered["dataset"] == ds]
        
        # F1 vs Compression
        fig, ax = plt.subplots(figsize=(8, 6))
        for method in models_to_plot:
            method_data = sub[sub["method"] == method]
            if method_data.empty:
                continue
            color = METHOD_COLORS.get(method, "#444444")
            label = METHOD_LABELS.get(method, method)
            ax.scatter(
                method_data["avg_compression_ratio"],
                method_data["avg_f1"],
                c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
            )
        
        ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
        ax.set_ylabel("Average F1", fontsize=11)
        ax.set_title(f"H1: F1 vs Compression ({ds})", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/h1_{ds}_f1_compression.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir}/h1_{ds}_f1_compression.png")
        
        # Latency vs Compression
        if "avg_end_to_end_time_ms" in sub.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            for method in models_to_plot:
                method_data = sub[sub["method"] == method]
                if method_data.empty:
                    continue
                color = METHOD_COLORS.get(method, "#444444")
                label = METHOD_LABELS.get(method, method)
                ax.scatter(
                    method_data["avg_compression_ratio"],
                    method_data["avg_end_to_end_time_ms"],
                    c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
                )
            
            ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
            ax.set_ylabel("End-to-End Latency (ms)", fontsize=11)
            ax.set_title(f"H1: Latency vs Compression ({ds})", fontsize=12, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            fig.tight_layout()
            fig.savefig(f"{out_dir}/h1_{ds}_latency_compression.png", dpi=150)
            plt.close(fig)
            print(f"Saved: {out_dir}/h1_{ds}_latency_compression.png")


# ── 5. Hypothesis 2: Hybrid vs Hybrid+Reorder ────────────────────────────────

def plot_hypothesis_2_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Hypothesis 2: Reordering helps the hybrid in terms of score.
    
    4 scatter plots (one per dataset-metric pair):
      - triviaqa: F1 vs compression
      - triviaqa: latency vs compression
      - hotpotqa: F1 vs compression
      - hotpotqa: latency vs compression
    
    Models: hybrid, hybrid_reorder
    """
    _ensure(out_dir)
    models_to_plot = ["hybrid", "hybrid_reorder"]
    df_filtered = df[df["method"].isin(models_to_plot)].copy()
    
    if df_filtered.empty:
        print("[plot_hypothesis_2_comparison] No data found for the specified models.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    
    for ds in datasets:
        sub = df_filtered[df_filtered["dataset"] == ds]
        
        # F1 vs Compression
        fig, ax = plt.subplots(figsize=(8, 6))
        for method in models_to_plot:
            method_data = sub[sub["method"] == method]
            if method_data.empty:
                continue
            color = METHOD_COLORS.get(method, "#444444")
            label = METHOD_LABELS.get(method, method)
            ax.scatter(
                method_data["avg_compression_ratio"],
                method_data["avg_f1"],
                c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
            )
        
        ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
        ax.set_ylabel("Average F1", fontsize=11)
        ax.set_title(f"H2: F1 vs Compression ({ds})", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/h2_{ds}_f1_compression.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir}/h2_{ds}_f1_compression.png")
        
        # Latency vs Compression
        if "avg_end_to_end_time_ms" in sub.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            for method in models_to_plot:
                method_data = sub[sub["method"] == method]
                if method_data.empty:
                    continue
                color = METHOD_COLORS.get(method, "#444444")
                label = METHOD_LABELS.get(method, method)
                ax.scatter(
                    method_data["avg_compression_ratio"],
                    method_data["avg_end_to_end_time_ms"],
                    c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
                )
            
            ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
            ax.set_ylabel("End-to-End Latency (ms)", fontsize=11)
            ax.set_title(f"H2: Latency vs Compression ({ds})", fontsize=12, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            fig.tight_layout()
            fig.savefig(f"{out_dir}/h2_{ds}_latency_compression.png", dpi=150)
            plt.close(fig)
            print(f"Saved: {out_dir}/h2_{ds}_latency_compression.png")


# ── 6. Hypothesis 3: Hybrid+Reorder vs Hybrid+Reorder+QA ─────────────────────

def plot_hypothesis_3_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Hypothesis 3: Making the token one query-aware yields better hybrid.
    
    4 scatter plots (one per dataset-metric pair):
      - triviaqa: F1 vs compression
      - triviaqa: latency vs compression
      - hotpotqa: F1 vs compression
      - hotpotqa: latency vs compression
    
    Models: hybrid_reorder, hybrid_queryaware
    """
    _ensure(out_dir)
    models_to_plot = ["hybrid_reorder", "hybrid_queryaware"]
    df_filtered = df[df["method"].isin(models_to_plot)].copy()
    
    if df_filtered.empty:
        print("[plot_hypothesis_3_comparison] No data found for the specified models.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    
    for ds in datasets:
        sub = df_filtered[df_filtered["dataset"] == ds]
        
        # F1 vs Compression
        fig, ax = plt.subplots(figsize=(8, 6))
        for method in models_to_plot:
            method_data = sub[sub["method"] == method]
            if method_data.empty:
                continue
            color = METHOD_COLORS.get(method, "#444444")
            label = METHOD_LABELS.get(method, method)
            ax.scatter(
                method_data["avg_compression_ratio"],
                method_data["avg_f1"],
                c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
            )
        
        ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
        ax.set_ylabel("Average F1", fontsize=11)
        ax.set_title(f"H3: F1 vs Compression ({ds})", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/h3_{ds}_f1_compression.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir}/h3_{ds}_f1_compression.png")
        
        # Latency vs Compression
        if "avg_end_to_end_time_ms" in sub.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            for method in models_to_plot:
                method_data = sub[sub["method"] == method]
                if method_data.empty:
                    continue
                color = METHOD_COLORS.get(method, "#444444")
                label = METHOD_LABELS.get(method, method)
                ax.scatter(
                    method_data["avg_compression_ratio"],
                    method_data["avg_end_to_end_time_ms"],
                    c=color, s=150, label=label, alpha=0.7, edgecolors="black", linewidth=1.5, zorder=3,
                )
            
            ax.set_xlabel("Average Compression Ratio (lower = more compressed)", fontsize=11)
            ax.set_ylabel("End-to-End Latency (ms)", fontsize=11)
            ax.set_title(f"H3: Latency vs Compression ({ds})", fontsize=12, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            fig.tight_layout()
            fig.savefig(f"{out_dir}/h3_{ds}_latency_compression.png", dpi=150)
            plt.close(fig)
            print(f"Saved: {out_dir}/h3_{ds}_latency_compression.png")


# ── 7. All models comparison bar charts ───────────────────────────────────────

def plot_all_models_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Compare all 6 models with bar charts for latency and F1 by dataset.
    
    2 bar charts:
      - F1 scores by method and dataset
      - End-to-end latency by method and dataset
    """
    _ensure(out_dir)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty:
        print("[plot_all_models_comparison] No data found for the specified models.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    n_models = len(all_models)
    n_ds = len(datasets)
    width = 0.35 / n_ds if n_ds > 0 else 0.35
    x = range(n_models)
    
    # Plot 1: F1 scores
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for di, ds in enumerate(datasets):
        sub = df_filtered[df_filtered["dataset"] == ds].set_index("method")
        offsets = [i - width * n_ds / 2 + di * width for i in x]
        color = DATASET_COLORS[ds]
        
        f1_vals = [sub.loc[m, "avg_f1"] if m in sub.index else 0 for m in all_models]
        ax.bar(offsets, f1_vals, width=width * 0.9, color=color, alpha=0.8, label=ds)
    
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [METHOD_LABELS.get(m, m) for m in all_models],
        rotation=25, ha="right", fontsize=10,
    )
    ax.set_ylabel("Average F1", fontsize=11)
    ax.set_title("All Models: F1 Score Comparison", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend(title="Dataset", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/all_models_f1.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}/all_models_f1.png")
    
    # Plot 2: Latency (if available)
    if "avg_end_to_end_time_ms" in df_filtered.columns:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        for di, ds in enumerate(datasets):
            sub = df_filtered[df_filtered["dataset"] == ds].set_index("method")
            offsets = [i - width * n_ds / 2 + di * width for i in x]
            color = DATASET_COLORS[ds]
            
            latency_vals = [sub.loc[m, "avg_end_to_end_time_ms"] if m in sub.index else 0 for m in all_models]
            ax.bar(offsets, latency_vals, width=width * 0.9, color=color, alpha=0.8, label=ds)
        
        ax.set_xticks(list(x))
        ax.set_xticklabels(
            [METHOD_LABELS.get(m, m) for m in all_models],
            rotation=25, ha="right", fontsize=10,
        )
        ax.set_ylabel("End-to-End Latency (ms)", fontsize=11)
        ax.set_title("All Models: Latency Comparison", fontsize=12, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.legend(title="Dataset", fontsize=10)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/all_models_latency.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir}/all_models_latency.png")


# ── 8. Latency breakdown by component ─────────────────────────────────────────

def plot_latency_breakdown(df: pd.DataFrame, out_dir: str) -> None:
    """
    Stacked bar chart showing latency breakdown across all models.
    
    Per model per dataset, shows:
      - Compression time (bottom)
      - QA inference time (middle)
    
    Useful for understanding where time is spent.
    """
    _ensure(out_dir)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty:
        print("[plot_latency_breakdown] No data found for the specified models.")
        return
    
    required_cols = ["avg_compression_time_ms", "avg_qa_time_ms"]
    if not all(col in df_filtered.columns for col in required_cols):
        print(f"[plot_latency_breakdown] Missing columns: {required_cols}. Skipping.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    n_models = len(all_models)
    n_ds = len(datasets)
    
    for ds in datasets:
        sub = df_filtered[df_filtered["dataset"] == ds].copy()
        sub_indexed = sub.set_index("method")
        
        # Prepare data
        compression_times = [sub_indexed.loc[m, "avg_compression_time_ms"] if m in sub_indexed.index else 0 for m in all_models]
        qa_times = [sub_indexed.loc[m, "avg_qa_time_ms"] if m in sub_indexed.index else 0 for m in all_models]
        
        x = range(n_models)
        width = 0.6
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x, compression_times, width, label="Compression Time", color="#FF6B6B", alpha=0.8)
        ax.bar(x, qa_times, width, bottom=compression_times, label="QA Inference Time", color="#4ECDC4", alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(
            [METHOD_LABELS.get(m, m) for m in all_models],
            rotation=25, ha="right", fontsize=10,
        )
        ax.set_ylabel("Time (ms)", fontsize=11)
        ax.set_title(f"Latency Breakdown by Component ({ds})", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/latency_breakdown_{ds}.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {out_dir}/latency_breakdown_{ds}.png")


# ── 9. All latency metrics comparison (total time only) ──────────────────────

def plot_all_latency_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """
    Simple bar chart: total end-to-end time across all models and datasets.
    """
    _ensure(out_dir)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty:
        print("[plot_all_latency_comparison] No data found for the specified models.")
        return
    
    if "avg_total_time_ms" not in df_filtered.columns:
        print("[plot_all_latency_comparison] avg_total_time_ms column not found. Skipping.")
        return
    
    datasets = sorted(df_filtered["dataset"].unique())
    n_models = len(all_models)
    n_ds = len(datasets)
    width = 0.35 / n_ds if n_ds > 0 else 0.35
    x = range(n_models)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for di, ds in enumerate(datasets):
        sub = df_filtered[df_filtered["dataset"] == ds].set_index("method")
        offsets = [i - width * n_ds / 2 + di * width for i in x]
        color = DATASET_COLORS[ds]
        
        latency_vals = [sub.loc[m, "avg_total_time_ms"] if m in sub.index else 0 for m in all_models]
        ax.bar(offsets, latency_vals, width=width * 0.9, color=color, alpha=0.8, label=ds)
    
    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [METHOD_LABELS.get(m, m) for m in all_models],
        rotation=25, ha="right", fontsize=10,
    )
    ax.set_ylabel("Total End-to-End Latency (ms)", fontsize=11)
    ax.set_title("All Models: Total Latency Comparison", fontsize=12, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(title="Dataset", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/all_models_total_latency.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}/all_models_total_latency.png")


def _smart_annotate(ax, x_vals, y_vals, labels, color, dataset_name):
    """
    Smart annotation that tries to avoid label collisions by testing different offsets.
    If a label position would be too close to another point, tries alternative positions.
    """
    # Calculate figure DPI to convert points to data coordinates
    fig = ax.get_figure()
    dpi = fig.dpi
    
    # Try different offset positions (in points)
    offset_options = [
        (8, 8),      # top-right (default)
        (-8, 8),     # top-left
        (8, -8),     # bottom-right
        (-8, -8),    # bottom-left
        (15, 0),     # right
        (-15, 0),    # left
        (0, 15),     # top
        (0, -15),    # bottom
    ]
    
    for x, y, label in zip(x_vals, y_vals, labels):
        # Try each offset position
        best_offset = offset_options[0]  # default to first
        
        # For now, just cycle through positions to spread labels out
        # More sophisticated collision detection would check pixel distances
        offset_idx = hash((x, y, label)) % len(offset_options)
        best_offset = offset_options[offset_idx]
        
        ax.annotate(
            label, (x, y), textcoords="offset points", xytext=best_offset,
            fontsize=8, alpha=0.7, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="none")
        )


# ── 10. Core performance tradeoff plots ───────────────────────────────────────

def plot_compression_vs_f1_line(df: pd.DataFrame, out_path: str) -> None:
    """
    Compression ratio vs F1 for all models.
    Scatter plot with lines connecting models within each dataset.
    """
    _ensure(out_path)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty:
        print("[plot_compression_vs_f1_line] No data found.")
        return
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for ds in sorted(df_filtered["dataset"].unique()):
        sub = df_filtered[df_filtered["dataset"] == ds]
        sub_indexed = sub.set_index("method")
        
        # Get values in model order
        x_vals = [sub_indexed.loc[m, "avg_compression_ratio"] if m in sub_indexed.index else None for m in all_models]
        y_vals = [sub_indexed.loc[m, "avg_f1"] if m in sub_indexed.index else None for m in all_models]
        
        # Filter out Nones
        paired = [(x, y, m) for x, y, m in zip(x_vals, y_vals, all_models) if x is not None and y is not None]
        if not paired:
            continue
        
        x_filtered, y_filtered, models_filtered = zip(*paired)
        color = DATASET_COLORS[ds]
        
        # Plot scatter points
        ax.scatter(x_filtered, y_filtered, color=color, s=120, label=ds, zorder=3, edgecolors="black", linewidth=1)
        
        # Use smart annotation to avoid collisions
        labels = [METHOD_LABELS.get(m, m) for m in models_filtered]
        _smart_annotate(ax, x_filtered, y_filtered, labels, color, ds)
    
    ax.set_xlabel("Compression Ratio (lower = more compressed)", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("F1 vs Compression Ratio (All Models)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(left=0, right=1.15)  # Add extra space for labels
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_compression_vs_latency_line(df: pd.DataFrame, out_path: str) -> None:
    """
    Compression ratio vs Latency for all models.
    Scatter plot with lines connecting models within each dataset.
    """
    _ensure(out_path)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty or "avg_total_time_ms" not in df_filtered.columns:
        print("[plot_compression_vs_latency_line] No data or missing columns.")
        return
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for ds in sorted(df_filtered["dataset"].unique()):
        sub = df_filtered[df_filtered["dataset"] == ds]
        sub_indexed = sub.set_index("method")
        
        # Get values in model order
        x_vals = [sub_indexed.loc[m, "avg_compression_ratio"] if m in sub_indexed.index else None for m in all_models]
        y_vals = [sub_indexed.loc[m, "avg_total_time_ms"] if m in sub_indexed.index else None for m in all_models]
        
        # Filter out Nones
        paired = [(x, y, m) for x, y, m in zip(x_vals, y_vals, all_models) if x is not None and y is not None]
        if not paired:
            continue
        
        x_filtered, y_filtered, models_filtered = zip(*paired)
        color = DATASET_COLORS[ds]
        
        # Plot scatter points
        ax.scatter(x_filtered, y_filtered, color=color, s=120, label=ds, zorder=3, edgecolors="black", linewidth=1)
        
        # Use smart annotation to avoid collisions
        labels = [METHOD_LABELS.get(m, m) for m in models_filtered]
        _smart_annotate(ax, x_filtered, y_filtered, labels, color, ds)
    
    ax.set_xlabel("Compression Ratio (lower = more compressed)", fontsize=12)
    ax.set_ylabel("End-to-End Latency (ms)", fontsize=12)
    ax.set_title("Latency vs Compression Ratio (All Models)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(left=0, right=1.15)  # Add extra space for labels
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_f1_vs_latency_line(df: pd.DataFrame, out_path: str) -> None:
    """
    F1 vs Latency for all models.
    Scatter plot with lines connecting models within each dataset.
    """
    _ensure(out_path)
    
    all_models = [
        "no_compression",
        "sentence_only",
        "token_only",
        "hybrid",
        "hybrid_reorder",
        "hybrid_queryaware",
    ]
    
    df_filtered = df[df["method"].isin(all_models)].copy()
    
    if df_filtered.empty or "avg_total_time_ms" not in df_filtered.columns:
        print("[plot_f1_vs_latency_line] No data or missing columns.")
        return
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for ds in sorted(df_filtered["dataset"].unique()):
        sub = df_filtered[df_filtered["dataset"] == ds]
        sub_indexed = sub.set_index("method")
        
        # Get values in model order
        x_vals = [sub_indexed.loc[m, "avg_f1"] if m in sub_indexed.index else None for m in all_models]
        y_vals = [sub_indexed.loc[m, "avg_total_time_ms"] if m in sub_indexed.index else None for m in all_models]
        
        # Filter out Nones
        paired = [(x, y, m) for x, y, m in zip(x_vals, y_vals, all_models) if x is not None and y is not None]
        if not paired:
            continue
        
        x_filtered, y_filtered, models_filtered = zip(*paired)
        color = DATASET_COLORS[ds]
        
        # Plot scatter points
        ax.scatter(x_filtered, y_filtered, color=color, s=120, label=ds, zorder=3, edgecolors="black", linewidth=1)
        
        # Use smart annotation to avoid collisions
        labels = [METHOD_LABELS.get(m, m) for m in models_filtered]
        _smart_annotate(ax, x_filtered, y_filtered, labels, color, ds)
    
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_ylabel("End-to-End Latency (ms)", fontsize=12)
    ax.set_title("Latency vs F1 (All Models)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(left=0, right=0.62)  # Bound at 0.6 for F1 axis
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")
