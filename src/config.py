"""Paramètres simples du projet Credit Risk."""

# Chemins des fichiers
RAW_DATA_PATH = "data/raw/credit_risk_dataset.csv"
CLEANED_DATA_PATH = "data/processed/credit_risk_cleaned.csv"
FEATURES_DATA_PATH = "data/processed/credit_risk_features.csv"

# Colonne cible à prédire (0 = remboursé, 1 = défaut)
TARGET_COL = "loan_status"

# Colonnes avec valeurs manquantes à imputer par la médiane
COLS_TO_IMPUTE = ["loan_int_rate", "person_emp_length"]

# Seuils pour supprimer les valeurs impossibles
MAX_AGE = 100
MAX_EMP_LENGTH = 60

# Colonnes catégorielles à encoder en One-Hot
CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

# Paramètres d'entraînement et de validation croisée
N_SPLITS = 5
RANDOM_STATE = 42
WEIGHT_LGB = 0.5
WEIGHT_XGB = 0.5
THRESHOLD = 0.5
