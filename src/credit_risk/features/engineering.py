"""Feature engineering and encoding for credit risk modeling."""

from __future__ import annotations

import pandas as pd

from credit_risk.config import FeaturesConfig


def _add_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific solvency and career stability ratios."""
    df["solvency_score"] = df["person_income"] / (df["loan_amnt"] + 1.0)
    df["age_to_emp_ratio"] = df["person_emp_length"] / df["person_age"].clip(lower=1)
    return df


def _encode_categoricals(
    df: pd.DataFrame, categorical_columns: tuple[str, ...], drop_first: bool
) -> pd.DataFrame:
    """Apply One-Hot Encoding to present nominal/ordinal categorical columns."""
    present_cols = [col for col in categorical_columns if col in df.columns]
    if not present_cols:
        return df
    return pd.get_dummies(df, columns=present_cols, drop_first=drop_first, dtype=int)


def build_features(
    df: pd.DataFrame, config: FeaturesConfig | None = None
) -> pd.DataFrame:
    """Transform a cleaned DataFrame into model-ready features."""
    cfg = config or FeaturesConfig()
    featured = df.copy()
    featured = _add_financial_ratios(featured)
    featured = _encode_categoricals(featured, cfg.categorical_columns, cfg.drop_first)
    return featured
