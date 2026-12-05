"""Data validation, missing-value imputation, and outlier removal."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from credit_risk.config import CleaningConfig

REQUIRED_NUMERIC_COLUMNS = ("person_age", "person_income", "loan_amnt", "person_emp_length")


@dataclass(frozen=True)
class CleaningReport:
    """Summary of transformations applied during data cleaning."""

    initial_rows: int
    duplicates_removed: int
    outliers_removed: int
    final_rows: int
    imputed_medians: dict[str, float]


def _validate_required_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")


def _impute_with_missing_flags(
    df: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add `<col>_is_missing` indicator flags and impute missing values with the median."""
    medians: dict[str, float] = {}
    for col in columns:
        if col not in df.columns:
            continue
        df[f"{col}_is_missing"] = df[col].isna().astype(int)
        median_val = float(df[col].median())
        df[col] = df[col].fillna(median_val)
        medians[col] = median_val
    return df, medians


def _remove_physical_outliers(
    df: pd.DataFrame, config: CleaningConfig
) -> tuple[pd.DataFrame, int]:
    """Filter out physically impossible ages and employment lengths."""
    before = len(df)
    valid_age = df["person_age"].between(config.min_person_age, config.max_person_age)
    valid_emp = df["person_emp_length"].between(0, config.max_emp_length)
    filtered = df.loc[valid_age & valid_emp].copy()
    return filtered, before - len(filtered)


def clean_dataset(
    df: pd.DataFrame, config: CleaningConfig | None = None
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean raw credit risk records without mutating the caller's DataFrame.

    Steps:
    1. Validate presence of core numeric columns.
    2. Remove exact duplicate rows (when enabled).
    3. Create missing-value binary indicator flags and impute numeric columns with median.
    4. Filter physically impossible values (e.g., age > 100 or employment length > 60).
    """
    cfg = config or CleaningConfig()
    _validate_required_columns(df, REQUIRED_NUMERIC_COLUMNS)

    cleaned = df.copy()
    initial_rows = len(cleaned)

    duplicates_removed = 0
    if cfg.drop_duplicates:
        before_dedup = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dedup - len(cleaned)

    cleaned, medians = _impute_with_missing_flags(cleaned, cfg.impute_columns)
    cleaned, outliers_removed = _remove_physical_outliers(cleaned, cfg)
    cleaned = cleaned.reset_index(drop=True)

    report = CleaningReport(
        initial_rows=initial_rows,
        duplicates_removed=duplicates_removed,
        outliers_removed=outliers_removed,
        final_rows=len(cleaned),
        imputed_medians=medians,
    )
    return cleaned, report
