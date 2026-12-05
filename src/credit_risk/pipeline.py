"""End-to-end orchestration for data cleaning, feature engineering, and model training."""

from __future__ import annotations

from pathlib import Path

from credit_risk.config import ProjectConfig, load_config
from credit_risk.data.clean import CleaningReport, clean_dataset
from credit_risk.data.load import load_dataset, save_dataset
from credit_risk.features.engineering import build_features
from credit_risk.models.train import TrainingArtifacts, train_ensemble


def run_cleaning_pipeline(
    config: ProjectConfig,
    input_path: str | Path | None = None,
    output_cleaned_path: str | Path | None = None,
    output_features_path: str | Path | None = None,
) -> CleaningReport:
    """Load raw CSV, clean records, build features, and persist processed datasets."""
    raw_df = load_dataset(input_path or config.data.raw_path)
    cleaned_df, report = clean_dataset(raw_df, config.cleaning)
    save_dataset(cleaned_df, output_cleaned_path or config.data.processed_path)

    features_df = build_features(cleaned_df, config.features)
    save_dataset(features_df, output_features_path or config.data.features_path)
    return report


def run_training_pipeline(
    config_path: str | Path = "configs/config.yaml",
    input_path: str | Path | None = None,
    save_models: bool = True,
) -> tuple[CleaningReport, TrainingArtifacts]:
    """Run the full end-to-end credit risk pipeline from raw CSV to blended CV evaluation."""
    config = load_config(config_path)
    report = run_cleaning_pipeline(config=config, input_path=input_path)
    features_df = load_dataset(config.data.features_path)
    artifacts = train_ensemble(
        df_features=features_df,
        target_column=config.data.target_column,
        config=config.training,
        models_dir=config.models_dir if save_models else None,
    )
    return report, artifacts
