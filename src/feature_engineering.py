"""Création de nouvelles variables métier et encodage des catégories."""

import pandas as pd

from src.config import CATEGORICAL_COLS


def create_features(df):
    """Ajoute des ratios financiers et encode les colonnes texte en nombres."""
    df = df.copy()

    # Ratios financiers utiles pour mesurer le risque
    df["solvency_score"] = df["person_income"] / (df["loan_amnt"] + 1)
    df["age_to_emp_ratio"] = df["person_emp_length"] / df["person_age"]

    # Encodage One-Hot des colonnes catégorielles présentes
    cols_to_encode = [col for col in CATEGORICAL_COLS if col in df.columns]
    if cols_to_encode:
        df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True, dtype=int)

    return df
