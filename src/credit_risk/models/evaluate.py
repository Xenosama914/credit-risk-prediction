"""Evaluation metrics and ensemble blending helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated out-of-fold evaluation results."""

    lgb_oof_auc: float
    xgb_oof_auc: float
    blend_oof_auc: float
    threshold: float
    classification_report_text: str


def blend_predictions(
    preds_lgb: np.ndarray,
    preds_xgb: np.ndarray,
    weight_lgb: float = 0.5,
    weight_xgb: float = 0.5,
) -> np.ndarray:
    """Compute a normalized weighted average of model probability predictions."""
    total_weight = weight_lgb + weight_xgb
    if total_weight <= 0:
        raise ValueError("Sum of blending weights must be strictly positive.")
    return (preds_lgb * weight_lgb + preds_xgb * weight_xgb) / total_weight


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    oof_lgb: np.ndarray,
    oof_xgb: np.ndarray,
    weight_lgb: float = 0.5,
    weight_xgb: float = 0.5,
    threshold: float = 0.5,
) -> EvaluationSummary:
    """Compute ROC-AUC scores and classification report for OOF predictions."""
    blended = blend_predictions(oof_lgb, oof_xgb, weight_lgb=weight_lgb, weight_xgb=weight_xgb)
    y_pred_class = (blended > threshold).astype(int)

    return EvaluationSummary(
        lgb_oof_auc=float(roc_auc_score(y_true, oof_lgb)),
        xgb_oof_auc=float(roc_auc_score(y_true, oof_xgb)),
        blend_oof_auc=float(roc_auc_score(y_true, blended)),
        threshold=threshold,
        classification_report_text=classification_report(y_true, y_pred_class),
    )
