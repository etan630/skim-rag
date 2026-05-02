"""
Paper-quality plots for SKIM experiment results.

Functions
---------
plot_f1_vs_compression          Scatter: compression ratio vs F1, one point per (dataset, method).
plot_ratio_sweep                Line chart: F1 & compression ratio as a hyperparameter varies.
plot_component_ablation         Grouped bar chart: EM and F1 by component condition and dataset.
plot_hypothesis_1_comparison    Scatter plots: hybrid vs sentence_only vs token_only.
plot_hypothesis_2_comparison    Scatter plots: hybrid vs hybrid_reorder.
plot_hypothesis_3_comparison    Scatter plots: hybrid_reorder vs hybrid_queryaware.
plot_all_models_comparison      Bar charts: latency and F1 across all models.

Visual encoding
---------------
Shape  : circle (o) = HotpotQA,  triangle (^) = TriviaQA
Color  : yellow  (#F5C400) = No compression
         blue    (#1A6FD4) = Token-only / Sentence-only
         orange  (#F5622D) = SKIM / Hybrid variants

Label placement uses `adjustText` which repels labels from each other and
from their anchor points after the figure is rendered, guaranteeing no
overlaps and no out-of-bounds text.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from adjustText import adjust_text

from src.utils.io import ensure_dir

# ── Global font sizes ─────────────────────────────────────────────────────────
LABEL_FS  = 16   # data-point labels
AXIS_FS   = 18   # axis labels
TITLE_FS  = 20   # chart title
TICK_FS   = 14   # tick labels
LEGEND_FS = 16   # legend text

# ── Visual encoding ───────────────────────────────────────────────────────────

DATASET_MARKERS = {
    "hotpotqa": "o",   # circle (stayed the same)
    "triviaqa":  "x",  # changed from triangle (^) to x
}

NO_COMPRESSION_COLOR = "#EE3B3B"   # Bright Red
SENTENCE_COLOR       = "#FFD700"   # Gold/Yellow
TOKEN_COLOR          = "#FF7F00"   # Safety Orange
HYBRID_COLOR         = "#32CD32"   # Lime Green

def _method_color(method: str) -> str:
    """Assigns specific colors based on the level of compression."""
    if "hybrid" in method:
        return HYBRID_COLOR
    if "token_only" in method:
        return TOKEN_COLOR
    if "sentence_only" in method:
        return SENTENCE_COLOR
    return NO_COMPRESSION_COLOR

# ── Updated Global Lists (Excluding Query-Aware) ─────────────────────────────

METHOD_LABELS = {
    "no_compression":    "No compression",
    "sentence_only":     "Sentence only",
    "sentence_only_0.3": "Sentence only",
    "token_only":        "Token only",
    "token_only_0.5":    "Token only",
    "hybrid":            "SKIM (hybrid)",
    "hybrid_reorder":    "SKIM + reorder",
}

ALL_MODELS = [
    "no_compression", "sentence_only", "token_only",
    "hybrid", "hybrid_reorder"
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _ensure(path: str) -> None:
    ensure_dir(path.rsplit("/", 1)[0] if "/" in path else ".")


def _add_encoding_legend(ax):
    shape_handles = [
        mlines.Line2D([], [], color="#555555", marker="o",
                      linestyle="None", markersize=12, label="HotpotQA"),
        mlines.Line2D([], [], color="#555555", marker="x",
                      linestyle="None", markersize=12, label="TriviaQA",
                      markeredgewidth=3), # Thicker X in legend
    ]
    ax.legend(handles=shape_handles, title="Dataset",
              fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="upper right", framealpha=0.92)

def _scatter_points(ax, dff, datasets, methods, x_col, y_col):
    texts, xs, ys = [], [], []
    for ds in datasets:
        sub = dff[dff["dataset"] == ds].set_index("method")
        marker = DATASET_MARKERS.get(ds, "o")
        for method in methods:
            # Explicitly skip queryaware or any method not in our list
            if method not in sub.index or method == "hybrid_queryaware":
                continue
                
            x = float(sub.loc[method, x_col])
            y = float(sub.loc[method, y_col])
            color = _method_color(method)
            
            # Thick 'x' and 'o' markers
            ax.scatter(x, y, c=color, marker=marker, s=250,
                       edgecolors="#333333", linewidths=3.5, zorder=4)
            
            label = METHOD_LABELS.get(method, method)
            t = ax.text(x, y, label,
                        fontsize=LABEL_FS, fontweight="bold",
                        color="#111111", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2",
                                  facecolor="white", edgecolor="none",
                                  alpha=0.85))
            texts.append(t)
            xs.append(x)
            ys.append(y)
    return texts, xs, ys

def _finish_scatter(ax, fig, texts, xs, ys, x_label, y_label, title,
                    x_right=None, y_top=None):
    # Formatting for thick X labels
    ax.set_xlabel(x_label, fontsize=AXIS_FS, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=AXIS_FS)
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=20)
    
    ax.tick_params(axis='both', labelsize=TICK_FS)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(left=0, right=x_right if x_right else ax.get_xlim()[1] * 1.1)
    ax.set_ylim(bottom=0, top=y_top)

    # Dataset legend in top right (No color legend)
    _add_encoding_legend(ax)
    
    if texts:
        # adjustText parameters for close proximity without connecting lines
        adjust_text(
            texts,
            x=xs, y=ys,
            ax=ax,
            expand=(1.2, 1.2),      # Pulls labels close to markers
            force_text=(0.4, 0.4),  # Minimal repulsion between labels
            force_points=(0.5, 0.5),# Minimal repulsion from dots
            only_move={"text": "xy", "points": "xy"},
        )

    fig.tight_layout()
    # Final boundary check: Expand limits if adjustText pushed labels out
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xl0, xl1 = ax.get_xlim()
    yl0, yl1 = ax.get_ylim()
    pad_x = (xl1 - xl0) * 0.05
    pad_y = (yl1 - yl0) * 0.05
    for t in texts:
        bb = t.get_window_extent(renderer=renderer)
        bd = bb.transformed(ax.transData.inverted())
        xl0 = min(xl0, bd.x0 - pad_x)
        xl1 = max(xl1, bd.x1 + pad_x)
        yl0 = min(yl0, bd.y0 - pad_y)
        yl1 = max(yl1, bd.y1 + pad_y)
    ax.set_xlim(max(0, xl0), xl1)
    ax.set_ylim(max(0, yl0), yl1)

# ── 1. F1 vs compression ratio scatter ───────────────────────────────────────

def plot_f1_vs_compression(df: pd.DataFrame, out_path: str) -> None:
    _ensure(out_path)
    fig, ax = plt.subplots(figsize=(11, 7))
    datasets = list(df["dataset"].unique()) if "dataset" in df.columns else ["all"]
    methods  = list(df["method"].unique())  if "method"  in df.columns else []
    texts, xs, ys = _scatter_points(ax, df, datasets, methods,
                                    "avg_compression_ratio", "avg_f1")
    _finish_scatter(ax, fig, texts, xs, ys,
                    "Average Compression Ratio  (lower = more compressed)",
                    "Average F1",
                    "F1 vs Compression Ratio by Method",
                    x_right=1.3)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── 2. Ratio sweep line charts ────────────────────────────────────────────────

def plot_ratio_sweep(rows: list[dict], sweep_key: str, out_path: str) -> None:
    _ensure(out_path)
    df = pd.DataFrame(rows)
    if sweep_key not in df.columns:
        print(f"[plot_ratio_sweep] key '{sweep_key}' not found — skipping.")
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

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    pretty_key = sweep_key.replace("_", " ").title()

    for ds, color in DATASET_COLORS.items():
        sub = grouped[grouped["dataset"] == ds].sort_values(sweep_key)
        if sub.empty:
            continue
        marker = DATASET_MARKERS.get(ds, "o")
        axes[0].plot(sub[sweep_key], sub["avg_f1"],
                     marker=marker, label=ds, color=color, markersize=9, linewidth=2)
        axes[1].plot(sub[sweep_key], sub["avg_compression_ratio"],
                     marker=marker, label=ds, color=color, markersize=9, linewidth=2)

    for ax, ylabel in zip(axes, ["Average F1", "Average Compression Ratio"]):
        ax.set_xlabel(pretty_key, fontsize=AXIS_FS)
        ax.set_ylabel(ylabel, fontsize=AXIS_FS)
        ax.tick_params(labelsize=TICK_FS)
        ax.legend(fontsize=LEGEND_FS)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    axes[0].set_title(f"F1 vs {pretty_key}", fontsize=TITLE_FS)
    axes[1].set_title(f"Compression Ratio vs {pretty_key}", fontsize=TITLE_FS)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── 3. Component ablation bar chart ──────────────────────────────────────────

COMPONENT_ORDER = [
    "no_compression", "sentence_only_0.3", "token_only_0.5",
    "hybrid", "hybrid_reorder", "hybrid_queryaware",
]


def plot_component_ablation(df: pd.DataFrame, out_path: str) -> None:
    _ensure(out_path)
    present = [m for m in COMPONENT_ORDER if m in df["method"].values] \
              or list(df["method"].unique())
    df_plot = df[df["method"].isin(present)].copy()
    df_plot["method"] = pd.Categorical(df_plot["method"], categories=present, ordered=True)
    df_plot = df_plot.sort_values("method")
    datasets = [d for d in DATASET_COLORS if d in df_plot["dataset"].values]
    n_ds  = len(datasets)
    width = 0.35 / n_ds
    x     = range(len(present))

    fig, ax = plt.subplots(figsize=(max(10, len(present) * 1.8), 6))
    for di, ds in enumerate(datasets):
        sub = df_plot[df_plot["dataset"] == ds].set_index("method")
        offsets_em = [i - width * n_ds / 2 + di * width for i in x]
        offsets_f1 = [o + width * n_ds for o in offsets_em]
        color  = DATASET_COLORS[ds]
        em_vals = [sub.loc[m, "avg_em"] if m in sub.index else 0 for m in present]
        f1_vals = [sub.loc[m, "avg_f1"] if m in sub.index else 0 for m in present]
        ax.bar(offsets_em, em_vals, width=width * 0.9, color=color, alpha=0.6,
               hatch="//", label=f"{ds} EM")
        ax.bar(offsets_f1, f1_vals, width=width * 0.9, color=color, alpha=0.9,
               label=f"{ds} F1")

    ax.set_xticks(list(x))
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in present],
                       rotation=20, ha="right", fontsize=TICK_FS)
    ax.set_ylabel("Score", fontsize=AXIS_FS)
    ax.set_title("Component Ablation: EM (hatched) and F1 (solid)",
                 fontsize=TITLE_FS, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=LEGEND_FS, ncol=2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Shared scatter helper for hypothesis plots ────────────────────────────────

def _hypothesis_scatter(dff, models, datasets,
                        x_col, y_col, x_label, y_label, title, out_path,
                        x_right=None, y_top=None):
    _ensure(out_path)
    fig, ax = plt.subplots(figsize=(11, 7))
    texts, xs, ys = _scatter_points(ax, dff, datasets, models, x_col, y_col)
    _finish_scatter(ax, fig, texts, xs, ys, x_label, y_label, title,
                    x_right=x_right, y_top=y_top)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── 4. Hypothesis 1 ───────────────────────────────────────────────────────────

def plot_hypothesis_1_comparison(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    models = ["sentence_only", "token_only", "hybrid"]
    dff    = df[df["method"].isin(models)]
    if dff.empty:
        print("[plot_hypothesis_1_comparison] No data.")
        return
    for ds in sorted(dff["dataset"].unique()):
        _hypothesis_scatter(
            dff, models, [ds],
            "avg_compression_ratio", "avg_f1",
            "Average Compression Ratio (lower = more compressed)", "Average F1",
            f"H1: F1 vs Compression ({ds})",
            f"{out_dir}/h1_{ds}_f1_compression.png", x_right=1.3,
        )
        if "avg_end_to_end_time_ms" in dff.columns:
            _hypothesis_scatter(
                dff, models, [ds],
                "avg_compression_ratio", "avg_end_to_end_time_ms",
                "Average Compression Ratio (lower = more compressed)", "End-to-End Latency (ms)",
                f"H1: Latency vs Compression ({ds})",
                f"{out_dir}/h1_{ds}_latency_compression.png", x_right=1.3,
            )


# ── 5. Hypothesis 2 ───────────────────────────────────────────────────────────

def plot_hypothesis_2_comparison(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    models = ["hybrid", "hybrid_reorder"]
    dff    = df[df["method"].isin(models)]
    if dff.empty:
        print("[plot_hypothesis_2_comparison] No data.")
        return
    for ds in sorted(dff["dataset"].unique()):
        _hypothesis_scatter(
            dff, models, [ds],
            "avg_compression_ratio", "avg_f1",
            "Average Compression Ratio (lower = more compressed)", "Average F1",
            f"H2: F1 vs Compression ({ds})",
            f"{out_dir}/h2_{ds}_f1_compression.png", x_right=1.3,
        )
        if "avg_end_to_end_time_ms" in dff.columns:
            _hypothesis_scatter(
                dff, models, [ds],
                "avg_compression_ratio", "avg_end_to_end_time_ms",
                "Average Compression Ratio (lower = more compressed)", "End-to-End Latency (ms)",
                f"H2: Latency vs Compression ({ds})",
                f"{out_dir}/h2_{ds}_latency_compression.png", x_right=1.3,
            )


# ── 6. Hypothesis 3 ───────────────────────────────────────────────────────────

def plot_hypothesis_3_comparison(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    models = ["hybrid_reorder", "hybrid_queryaware"]
    dff    = df[df["method"].isin(models)]
    if dff.empty:
        print("[plot_hypothesis_3_comparison] No data.")
        return
    for ds in sorted(dff["dataset"].unique()):
        _hypothesis_scatter(
            dff, models, [ds],
            "avg_compression_ratio", "avg_f1",
            "Average Compression Ratio (lower = more compressed)", "Average F1",
            f"H3: F1 vs Compression ({ds})",
            f"{out_dir}/h3_{ds}_f1_compression.png", x_right=1.3,
        )
        if "avg_end_to_end_time_ms" in dff.columns:
            _hypothesis_scatter(
                dff, models, [ds],
                "avg_compression_ratio", "avg_end_to_end_time_ms",
                "Average Compression Ratio (lower = more compressed)", "End-to-End Latency (ms)",
                f"H3: Latency vs Compression ({ds})",
                f"{out_dir}/h3_{ds}_latency_compression.png", x_right=1.3,
            )


# ── 7. All models comparison bar charts ───────────────────────────────────────

def plot_all_models_comparison(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    all_models = [
        "no_compression", "sentence_only", "token_only",
        "hybrid", "hybrid_reorder", "hybrid_queryaware",
    ]
    dff = df[df["method"].isin(all_models)]
    if dff.empty:
        print("[plot_all_models_comparison] No data.")
        return

    datasets = sorted(dff["dataset"].unique())
    n_ds  = len(datasets)
    width = 0.35 / n_ds if n_ds else 0.35
    x     = range(len(all_models))

    for metric, ylabel, title, fname in [
        ("avg_f1",                "Average F1",              "All Models: F1 Score Comparison",  "all_models_f1.png"),
        ("avg_end_to_end_time_ms","End-to-End Latency (ms)", "All Models: Latency Comparison",   "all_models_latency.png"),
    ]:
        if metric not in dff.columns:
            continue
        fig, ax = plt.subplots(figsize=(14, 6))
        for di, ds in enumerate(datasets):
            sub     = dff[dff["dataset"] == ds].set_index("method")
            offsets = [i - width * n_ds / 2 + di * width for i in x]
            color   = DATASET_COLORS[ds]
            vals    = [sub.loc[m, metric] if m in sub.index else 0 for m in all_models]
            ax.bar(offsets, vals, width=width * 0.9, color=color, alpha=0.85, label=ds)

        ax.set_xticks(list(x))
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in all_models],
                           rotation=25, ha="right", fontsize=TICK_FS)
        ax.set_ylabel(ylabel, fontsize=AXIS_FS)
        ax.set_title(title, fontsize=TITLE_FS, fontweight="bold")
        ax.set_ylim(0, 1) if metric == "avg_f1" else ax.set_ylim(bottom=0)
        ax.legend(title="Dataset", fontsize=LEGEND_FS)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/{fname}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_dir}/{fname}")


# ── 8. Latency breakdown ──────────────────────────────────────────────────────

def plot_latency_breakdown(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    all_models = [
        "no_compression", "sentence_only", "token_only",
        "hybrid", "hybrid_reorder", "hybrid_queryaware",
    ]
    dff      = df[df["method"].isin(all_models)]
    required = ["avg_compression_time_ms", "avg_qa_time_ms"]
    if dff.empty or not all(c in dff.columns for c in required):
        print("[plot_latency_breakdown] Missing columns or empty. Skipping.")
        return

    for ds in sorted(dff["dataset"].unique()):
        sub        = dff[dff["dataset"] == ds].set_index("method")
        comp_times = [sub.loc[m, "avg_compression_time_ms"] if m in sub.index else 0 for m in all_models]
        qa_times   = [sub.loc[m, "avg_qa_time_ms"]          if m in sub.index else 0 for m in all_models]
        x          = range(len(all_models))

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x, comp_times, 0.6, label="Compression Time",  color="#FF6B6B", alpha=0.85)
        ax.bar(x, qa_times,   0.6, bottom=comp_times,          label="QA Inference Time", color="#4ECDC4", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in all_models],
                           rotation=25, ha="right", fontsize=TICK_FS)
        ax.set_ylabel("Time (ms)", fontsize=AXIS_FS)
        ax.set_title(f"Latency Breakdown by Component ({ds})",
                     fontsize=TITLE_FS, fontweight="bold")
        ax.legend(fontsize=LEGEND_FS)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/latency_breakdown_{ds}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_dir}/latency_breakdown_{ds}.png")


# ── 9. Total latency comparison ───────────────────────────────────────────────

def plot_all_latency_comparison(df: pd.DataFrame, out_dir: str) -> None:
    _ensure(out_dir)
    all_models = [
        "no_compression", "sentence_only", "token_only",
        "hybrid", "hybrid_reorder", "hybrid_queryaware",
    ]
    dff = df[df["method"].isin(all_models)]
    if dff.empty or "avg_total_time_ms" not in dff.columns:
        print("[plot_all_latency_comparison] No data or missing column. Skipping.")
        return

    datasets = sorted(dff["dataset"].unique())
    n_ds  = len(datasets)
    width = 0.35 / n_ds if n_ds else 0.35
    x     = range(len(all_models))

    fig, ax = plt.subplots(figsize=(14, 6))
    for di, ds in enumerate(datasets):
        sub     = dff[dff["dataset"] == ds].set_index("method")
        offsets = [i - width * n_ds / 2 + di * width for i in x]
        vals    = [sub.loc[m, "avg_total_time_ms"] if m in sub.index else 0 for m in all_models]
        ax.bar(offsets, vals, width=width * 0.9, color=DATASET_COLORS[ds], alpha=0.85, label=ds)

    ax.set_xticks(list(x))
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in all_models],
                       rotation=25, ha="right", fontsize=TICK_FS)
    ax.set_ylabel("Total End-to-End Latency (ms)", fontsize=AXIS_FS)
    ax.set_title("All Models: Total Latency Comparison", fontsize=TITLE_FS, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(title="Dataset", fontsize=LEGEND_FS)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/all_models_total_latency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir}/all_models_total_latency.png")


# ── 10. Core performance tradeoff plots ───────────────────────────────────────

ALL_MODELS = [
    "no_compression", "sentence_only", "token_only",
    "hybrid", "hybrid_reorder", "hybrid_queryaware",
]


def _core_scatter(df: pd.DataFrame, x_col: str, y_col: str,
                  x_label: str, y_label: str, title: str,
                  out_path: str, x_right: float | None = None,
                  y_top: float | None = None) -> None:
    """Generic scatter for the three core tradeoff plots."""
    _ensure(out_path)
    dff = df[df["method"].isin(ALL_MODELS)].copy()
    if dff.empty or y_col not in dff.columns:
        print(f"[{out_path}] No data or missing column '{y_col}'.")
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    texts, xs, ys = _scatter_points(
        ax, dff, sorted(dff["dataset"].unique()), ALL_MODELS, x_col, y_col
    )
    _finish_scatter(ax, fig, texts, xs, ys, x_label, y_label, title,
                    x_right=x_right, y_top=y_top)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_compression_vs_f1_line(df: pd.DataFrame, out_path: str) -> None:
    _core_scatter(
        df,
        x_col="avg_compression_ratio", y_col="avg_f1",
        x_label="Compression Ratio (lower = more compressed)",
        y_label="F1 Score",
        title="F1 vs Compression Ratio (All Models)",
        out_path=out_path,
        x_right=1.3,
    )


def plot_compression_vs_latency_line(df: pd.DataFrame, out_path: str) -> None:
    _core_scatter(
        df,
        x_col="avg_compression_ratio", y_col="avg_total_time_ms",
        x_label="Compression Ratio (lower = more compressed)",
        y_label="End-to-End Latency (ms)",
        title="Latency vs Compression Ratio (All Models)",
        out_path=out_path,
        x_right=1.3,
    )


def plot_f1_vs_latency_line(df: pd.DataFrame, out_path: str) -> None:
    _core_scatter(
        df,
        x_col="avg_f1", y_col="avg_total_time_ms",
        x_label="F1 Score",
        y_label="End-to-End Latency (ms)",
        title="Latency vs F1 (All Models)",
        out_path=out_path,
        x_right=0.7,
    )