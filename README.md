# Prédiction du Risque de Crédit — Pipeline ML

Projet de Machine Learning de bout en bout pour prédire le risque de défaut de paiement (`loan_status`) à partir de données financières, avec **LightGBM** et **XGBoost**.

## Structure du projet

```text
├── data/
│   ├── raw/                         # Placer le fichier brut credit_risk_dataset.csv ici
│   └── processed/                   # Données nettoyées et encodées générées automatiquement
├── models/                          # Dossier prévu pour les modèles sauvegardés
├── notebooks/
│   └── Credit_Risk_Model_End_To_End.ipynb  # Notebook exploratoire complet
├── src/
│   ├── config.py                    # Paramètres simples (chemins, colonnes, seuils)
│   ├── data_cleaning.py             # Nettoyage des données (doublons, NaN, valeurs aberrantes)
│   ├── feature_engineering.py       # Création de ratios financiers et encodage One-Hot
│   └── train_model.py               # Validation croisée 5-Fold (LightGBM + XGBoost) et blending
├── tests/
│   └── test_pipeline.py             # Tests unitaires simples
├── main.py                          # Script principal pour lancer tout le pipeline
├── requirements.txt                 # Bibliothèques Python nécessaires
└── README.md
```

## Étapes du pipeline

1. **Nettoyage des données (`src/data_cleaning.py`)**
   - Suppression des doublons.
   - Ajout d'indicateurs de valeurs manquantes (`*_is_missing`) et imputation par la médiane pour `loan_int_rate` et `person_emp_length`.
   - Suppression des valeurs physiquement impossibles (`person_age > 100` et `person_emp_length > 60`).
2. **Feature Engineering (`src/feature_engineering.py`)**
   - `solvency_score = person_income / (loan_amnt + 1)`
   - `age_to_emp_ratio = person_emp_length / person_age`
   - Encodage One-Hot (`pd.get_dummies`) des variables catégorielles.
3. **Modélisation (`src/train_model.py`)**
   - Validation croisée stratifiée à 5 folds (`StratifiedKFold`).
   - Entraînement de **LightGBM** (`is_unbalance=True`) et **XGBoost** (`scale_pos_weight`).
   - Combinaison des deux modèles par moyenne pondérée (50 % / 50 %) évaluée avec le **ROC-AUC**.

## Installation et utilisation

1. Installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Placer le fichier `credit_risk_dataset.csv` dans `data/raw/`.

3. Lancer le pipeline complet :

```bash
python main.py
```

## Lancer les tests

```bash
python -m unittest discover -s tests -v
```
