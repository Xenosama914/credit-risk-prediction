"""Fonctions de chargement et de nettoyage des données."""

import os
import pandas as pd

from src.config import COLS_TO_IMPUTE, MAX_AGE, MAX_EMP_LENGTH


def load_data(file_path):
    """Charge un fichier CSV et vérifie qu'il existe bien."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Fichier introuvable : '{file_path}'. "
            "Placez 'credit_risk_dataset.csv' dans le dossier 'data/raw/'."
        )
    return pd.read_csv(file_path)


def clean_data(df):
    """Nettoie les données brutes :
    1. Supprime les doublons exacts.
    2. Crée une colonne indicateur pour les valeurs manquantes et remplit par la médiane.
    3. Supprime les valeurs physiquement impossibles (âge > 100, ancienneté > 60).
    """
    df = df.copy()

    # 1. Supprimer les lignes dupliquées
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Gérer les valeurs manquantes sans modifier df en place
    for col in COLS_TO_IMPUTE:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isnull().astype(int)
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    # 3. Supprimer les valeurs aberrantes (erreurs de saisie)
    df = df[df["person_age"] <= MAX_AGE]
    df = df[df["person_emp_length"] <= MAX_EMP_LENGTH]

    return df.reset_index(drop=True)


def save_data(df, file_path):
    """Enregistre un DataFrame en CSV en créant le dossier parent si besoin."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
