import pandas as pd
from src.utils.io import ensure_dir


def save_summary_table(df: pd.DataFrame, path: str) -> None:
    ensure_dir(path.rsplit("/", 1)[0] if "/" in path else ".")
    df.to_csv(path, index=False)