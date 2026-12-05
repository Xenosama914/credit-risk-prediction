"""Script principal pour exécuter tout le pipeline de bout en bout."""

from src.config import CLEANED_DATA_PATH, FEATURES_DATA_PATH, RAW_DATA_PATH
from src.data_cleaning import clean_data, load_data, save_data
from src.feature_engineering import create_features
from src.train_model import train_and_evaluate


def main():
    # 1. Charger et nettoyer les données brutes
    print("1. Chargement et nettoyage des données...")
    raw_df = load_data(RAW_DATA_PATH)
    cleaned_df = clean_data(raw_df)
    save_data(cleaned_df, CLEANED_DATA_PATH)
    print(f"   Données nettoyées : {cleaned_df.shape[0]} lignes, {cleaned_df.shape[1]} colonnes.")

    # 2. Créer les nouvelles variables (Feature Engineering)
    print("2. Création des variables et encodage...")
    features_df = create_features(cleaned_df)
    save_data(features_df, FEATURES_DATA_PATH)
    print(f"   Dataset prêt pour le modèle : {features_df.shape[1]} colonnes.")

    # 3. Entraîner et évaluer les modèles
    print("3. Entraînement des modèles...")
    train_and_evaluate(features_df)


if __name__ == "__main__":
    main()
