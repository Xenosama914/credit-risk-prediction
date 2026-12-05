"""Unit tests for blending and evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.models.evaluate import blend_predictions, evaluate_predictions


class TestEvaluation(unittest.TestCase):
    def test_blend_predictions_weighted_average(self) -> None:
        lgb_preds = np.array([0.2, 0.8])
        xgb_preds = np.array([0.4, 0.6])
        blended = blend_predictions(lgb_preds, xgb_preds, weight_lgb=0.5, weight_xgb=0.5)
        np.testing.assert_allclose(blended, np.array([0.3, 0.7]))

    def test_blend_predictions_rejects_non_positive_weights(self) -> None:
        with self.assertRaises(ValueError):
            blend_predictions(np.array([0.5]), np.array([0.5]), weight_lgb=0.0, weight_xgb=0.0)

    def test_evaluate_predictions_returns_valid_aucs(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        oof_lgb = np.array([0.1, 0.2, 0.8, 0.9])
        oof_xgb = np.array([0.15, 0.25, 0.75, 0.85])
        summary = evaluate_predictions(y_true, oof_lgb, oof_xgb)
        self.assertAlmostEqual(summary.lgb_oof_auc, 1.0)
        self.assertAlmostEqual(summary.xgb_oof_auc, 1.0)
        self.assertAlmostEqual(summary.blend_oof_auc, 1.0)
        self.assertIn("precision", summary.classification_report_text)


if __name__ == "__main__":
    unittest.main()
