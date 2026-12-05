"""Unit tests for feature engineering and categorical encoding."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.features.engineering import build_features


class TestBuildFeatures(unittest.TestCase):
    def test_adds_financial_ratios_and_encodes_categoricals(self) -> None:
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

        featured = build_features(df)

        self.assertIn("solvency_score", featured.columns)
        self.assertIn("age_to_emp_ratio", featured.columns)
        self.assertAlmostEqual(featured.loc[0, "solvency_score"], 50000 / 10001.0)
        self.assertAlmostEqual(featured.loc[0, "age_to_emp_ratio"], 5.0 / 25)
        self.assertNotIn("person_home_ownership", featured.columns)
        self.assertTrue(any(col.startswith("loan_intent_") for col in featured.columns))


if __name__ == "__main__":
    unittest.main()
