"""Unit tests for data cleaning logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config import CleaningConfig
from credit_risk.data.clean import clean_dataset


class TestCleanDataset(unittest.TestCase):
    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "person_age": [25, 25, 144, 30, 40],
                "person_income": [50000, 50000, 60000, 70000, 80000],
                "person_emp_length": [3.0, 3.0, 5.0, np.nan, 123.0],
                "loan_amnt": [10000, 10000, 12000, 15000, 20000],
                "loan_int_rate": [10.0, 10.0, np.nan, 12.0, 14.0],
                "loan_status": [0, 0, 1, 0, 1],
            }
        )

    def test_cleans_duplicates_outliers_and_missing_values(self) -> None:
        raw = self._sample_df()
        cleaned, report = clean_dataset(raw, CleaningConfig())

        # Row 0 & 1 are duplicates -> 1 removed; age=144 and emp_length=123 -> 2 outliers removed
        self.assertEqual(report.initial_rows, 5)
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.outliers_removed, 2)
        self.assertEqual(report.final_rows, 2)

        self.assertFalse(cleaned["loan_int_rate"].isna().any())
        self.assertFalse(cleaned["person_emp_length"].isna().any())
        self.assertEqual(cleaned["person_emp_length_is_missing"].tolist(), [0, 1])

    def test_does_not_mutate_input_dataframe(self) -> None:
        raw = self._sample_df()
        raw_copy = raw.copy(deep=True)
        _ = clean_dataset(raw)
        pd.testing.assert_frame_equal(raw, raw_copy)

    def test_raises_when_required_columns_missing(self) -> None:
        df = pd.DataFrame({"person_age": [25]})
        with self.assertRaises(ValueError):
            clean_dataset(df)


if __name__ == "__main__":
    unittest.main()
