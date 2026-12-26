from __future__ import annotations

import pandas as pd


def aggregate_results(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["dataset", "method"], dropna=False)
        .agg(
            num_examples=("f1", "size"),
            avg_em=("em", "mean"),
            avg_f1=("f1", "mean"),
            avg_orig_tokens=("original_tokens", "mean"),
            avg_compressed_tokens=("compressed_tokens", "mean"),
            avg_compression_ratio=("compression_ratio", "mean"),
            avg_compression_time_ms=("total_compression_time_ms", "mean"),
            avg_qa_time_ms=("qa_inference_time_ms", "mean"),
            avg_total_time_ms=("end_to_end_time_ms", "mean"),
        )
        .reset_index()
    )
    return summary