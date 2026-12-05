"""Configuration loader and typed settings for the credit risk pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


@dataclass(frozen=True)
class DataConfig:
    raw_path: Path = Path("data/raw/credit_risk_dataset.csv")
    processed_path: Path = Path("data/processed/credit_risk_cleaned.csv")
    features_path: Path = Path("data/processed/credit_risk_features.csv")
    target_column: str = "loan_status"


@dataclass(frozen=True)
class CleaningConfig:
    impute_columns: tuple[str, ...] = ("loan_int_rate", "person_emp_length")
    max_person_age: int = 100
    min_person_age: int = 18
    max_emp_length: int = 60
    drop_duplicates: bool = True


@dataclass(frozen=True)
class FeaturesConfig:
    categorical_columns: tuple[str, ...] = (
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    )
    drop_first: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    n_splits: int = 5
    random_state: int = 42
    early_stopping_rounds: int = 50
    classification_threshold: float = 0.5
    manual_review_threshold: float = 0.6
    lightgbm_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "is_unbalance": True,
            "verbose": -1,
        }
    )
    xgboost_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "eval_metric": "auc",
        }
    )
    weight_lgb: float = 0.5
    weight_xgb: float = 0.5


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    models_dir: Path = Path("models")
    figures_dir: Path = Path("reports/figures")


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    """Load project configuration from a YAML file, falling back to defaults."""
    path = Path(config_path)
    if not path.exists():
        return ProjectConfig()

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    data_raw = raw.get("data", {})
    clean_raw = raw.get("cleaning", {})
    feat_raw = raw.get("features", {})
    train_raw = raw.get("training", {})
    blend_raw = train_raw.get("blending", {})
    artifacts_raw = raw.get("artifacts", {})

    return ProjectConfig(
        data=DataConfig(
            raw_path=Path(data_raw.get("raw_path", DataConfig.raw_path)),
            processed_path=Path(data_raw.get("processed_path", DataConfig.processed_path)),
            features_path=Path(data_raw.get("features_path", DataConfig.features_path)),
            target_column=data_raw.get("target_column", DataConfig.target_column),
        ),
        cleaning=CleaningConfig(
            impute_columns=tuple(clean_raw.get("impute_columns", CleaningConfig.impute_columns)),
            max_person_age=int(clean_raw.get("max_person_age", CleaningConfig.max_person_age)),
            min_person_age=int(clean_raw.get("min_person_age", CleaningConfig.min_person_age)),
            max_emp_length=int(clean_raw.get("max_emp_length", CleaningConfig.max_emp_length)),
            drop_duplicates=bool(clean_raw.get("drop_duplicates", CleaningConfig.drop_duplicates)),
        ),
        features=FeaturesConfig(
            categorical_columns=tuple(
                feat_raw.get("categorical_columns", FeaturesConfig.categorical_columns)
            ),
            drop_first=bool(feat_raw.get("drop_first", FeaturesConfig.drop_first)),
        ),
        training=TrainingConfig(
            n_splits=int(train_raw.get("n_splits", TrainingConfig.n_splits)),
            random_state=int(train_raw.get("random_state", TrainingConfig.random_state)),
            early_stopping_rounds=int(
                train_raw.get("early_stopping_rounds", TrainingConfig.early_stopping_rounds)
            ),
            classification_threshold=float(
                train_raw.get("classification_threshold", TrainingConfig.classification_threshold)
            ),
            manual_review_threshold=float(
                train_raw.get("manual_review_threshold", TrainingConfig.manual_review_threshold)
            ),
            lightgbm_params=train_raw.get(
                "lightgbm", TrainingConfig().lightgbm_params
            ),
            xgboost_params=train_raw.get(
                "xgboost", TrainingConfig().xgboost_params
            ),
            weight_lgb=float(blend_raw.get("weight_lgb", TrainingConfig.weight_lgb)),
            weight_xgb=float(blend_raw.get("weight_xgb", TrainingConfig.weight_xgb)),
        ),
        models_dir=Path(artifacts_raw.get("models_dir", "models")),
        figures_dir=Path(artifacts_raw.get("figures_dir", "reports/figures")),
    )
