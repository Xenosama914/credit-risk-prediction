"""Tests simples pour vérifier le nettoyage, les variables et le blending."""

import unittest

import numpy as np
import pandas as pd

from src.data_cleaning import clean_data
from src.feature_engineering import create_features
from src.train_model import blend_predictions


class TestCreditRiskPipeline(unittest.TestCase):
    def test_clean_data_removes_duplicates_outliers_and_nans(self):
        df = pd.DataFrame(
            {
                "person_age": [25, 25, 144, 30],
                "person_income": [50000, 50000, 60000, 70000],
                "person_emp_length": [3.0, 3.0, 5.0, np.nan],
                "loan_amnt": [10000, 10000, 12000, 15000],
                "loan_int_rate": [10.0, 10.0, np.nan, 12.0],
                "loan_status": [0, 0, 1, 0],
            }
        )

        cleaned = clean_data(df)

        # 1 doublon supprimé + 1 âge impossible (144) supprimé -> il reste 2 lignes
        self.assertEqual(len(cleaned), 2)
        self.assertFalse(cleaned["person_emp_length"].isnull().any())
        self.assertEqual(cleaned["person_emp_length_is_missing"].tolist(), [0, 1])

    def test_create_features_adds_ratios_and_encodes_categories(self):
        df = pd.DataFrame(
            {
                "person_age": [25, 40],
                "person_income": [50000, 100000],
                "person_emp_length": [5.0, 10.0],
                "loan_amnt": [10000, 20000],
                "person_home_ownership": ["RENT", "OWN"],
                "loan_intent": ["EDUCATION", "MEDICAL"],
                "loan_grade": ["A", "B"],
                "cb_person_default_on_file": ["N", "Y"],
                "loan_status": [0, 1],
            }
        )

        featured = create_features(df)

        self.assertIn("solvency_score", featured.columns)
        self.assertIn("age_to_emp_ratio", featured.columns)
        self.assertNotIn("person_home_ownership", featured.columns)

    def test_blend_predictions_averages_models(self):
        preds_lgb = np.array([0.2, 0.8])
        preds_xgb = np.array([0.4, 0.6])
        blended = blend_predictions(preds_lgb, preds_xgb)
        np.testing.assert_allclose(blended, np.array([0.3, 0.7]))


if __name__ == "__main__":
    unittest.main()
