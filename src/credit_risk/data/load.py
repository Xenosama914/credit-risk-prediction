"""Dataset I/O helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset into a DataFrame with an actionable missing-file error."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Place 'credit_risk_dataset.csv' inside 'data/raw/' or pass --input-path."
        )
    return pd.read_csv(csv_path)


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a DataFrame to CSV, creating parent directories when needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
