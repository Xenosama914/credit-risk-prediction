"""Stratified K-Fold training for LightGBM and XGBoost ensemble models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_risk.config import TrainingConfig
from credit_risk.models.evaluate import EvaluationSummary, evaluate_predictions


@dataclass
class TrainingArtifacts:
    """Trained fold models, out-of-fold predictions, and CV metrics."""

    lgb_models: list[Any]
    xgb_models: list[Any]
    oof_preds_lgb: np.ndarray
    oof_preds_xgb: np.ndarray
    fold_scores: list[dict[str, float]]
    summary: EvaluationSummary


def _import_boosting_libraries() -> tuple[Any, Any]:
    try:
        import lightgbm as lgb
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "Both 'lightgbm' and 'xgboost' are required for training. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc
    return lgb, XGBClassifier


def _train_lgb_fold(
    lgb_module: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: TrainingConfig,
) -> tuple[Any, np.ndarray]:
    params = dict(config.lightgbm_params)
    params.setdefault("random_state", config.random_state)
    model = lgb_module.LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb_module.early_stopping(stopping_rounds=config.early_stopping_rounds, verbose=False)],
    )
    preds = model.predict_proba(X_val)[:, 1]
    return model, preds


def _train_xgb_fold(
    xgb_cls: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: TrainingConfig,
) -> tuple[Any, np.ndarray]:
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    if positives == 0:
        raise ValueError("Training fold contains zero positive samples.")

    params = dict(config.xgboost_params)
    params.setdefault("random_state", config.random_state)
    params["scale_pos_weight"] = negatives / positives
    params["early_stopping_rounds"] = config.early_stopping_rounds

    model = xgb_cls(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    preds = model.predict_proba(X_val)[:, 1]
    return model, preds


def train_ensemble(
    df_features: pd.DataFrame,
    target_column: str = "loan_status",
    config: TrainingConfig | None = None,
    models_dir: str | Path | None = None,
) -> TrainingArtifacts:
    """Train Stratified K-Fold LightGBM + XGBoost models and compute blended OOF metrics."""
    cfg = config or TrainingConfig()
    lgb_module, xgb_cls = _import_boosting_libraries()

    if target_column not in df_features.columns:
        raise ValueError(f"Target column '{target_column}' not found in feature matrix.")

    X = df_features.drop(columns=[target_column])
    y = df_features[target_column]

    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    lgb_models: list[Any] = []
    xgb_models: list[Any] = []
    fold_scores: list[dict[str, float]] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        model_lgb, preds_lgb = _train_lgb_fold(lgb_module, X_train, y_train, X_val, y_val, cfg)
        model_xgb, preds_xgb = _train_xgb_fold(xgb_cls, X_train, y_train, X_val, y_val, cfg)

        oof_lgb[val_idx] = preds_lgb
        oof_xgb[val_idx] = preds_xgb
        lgb_models.append(model_lgb)
        xgb_models.append(model_xgb)

        fold_scores.append(
            {
                "fold": float(fold),
                "lgb_auc": float(roc_auc_score(y_val, preds_lgb)),
                "xgb_auc": float(roc_auc_score(y_val, preds_xgb)),
            }
        )

    summary = evaluate_predictions(
        y_true=y,
        oof_lgb=oof_lgb,
        oof_xgb=oof_xgb,
        weight_lgb=cfg.weight_lgb,
        weight_xgb=cfg.weight_xgb,
        threshold=cfg.classification_threshold,
    )

    if models_dir is not None:
        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(lgb_models, out_dir / "lightgbm_folds.joblib")
        joblib.dump(xgb_models, out_dir / "xgboost_folds.joblib")

    return TrainingArtifacts(
        lgb_models=lgb_models,
        xgb_models=xgb_models,
        oof_preds_lgb=oof_lgb,
        oof_preds_xgb=oof_xgb,
        fold_scores=fold_scores,
        summary=summary,
    )
