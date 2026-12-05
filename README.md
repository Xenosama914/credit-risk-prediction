# Credit Risk Prediction — End-to-End ML Pipeline

An end-to-end machine learning pipeline for predicting loan default risk (`loan_status`) using domain-driven data cleaning, financial feature engineering, and a Stratified 5-Fold blended ensemble of **LightGBM** and **XGBoost**.

## Project Structure

```text
├── configs/
│   └── config.yaml                  # Pipeline hyperparameters, thresholds, and paths
├── data/
│   ├── raw/                         # Place raw credit_risk_dataset.csv here (gitignored)
│   └── processed/                   # Cleaned & feature-engineered datasets (gitignored)
├── models/                          # Saved fold models (gitignored)
├── notebooks/
│   └── Credit_Risk_Model_End_To_End.ipynb  # Exploratory & prototyping notebook
├── reports/
│   └── figures/                     # Generated plots and visual reports
├── scripts/
│   ├── clean_data.py                # CLI script for data cleaning & feature generation
│   └── train_model.py               # CLI script for CV training & OOF evaluation
├── src/
│   └── credit_risk/
│       ├── config.py                # Typed YAML configuration loader
│       ├── pipeline.py              # End-to-end orchestration
│       ├── data/
│       │   ├── load.py              # Dataset I/O helpers
│       │   └── clean.py             # Deduplication, missing flags, median imputation, outliers
│       ├── features/
│       │   └── engineering.py       # Financial ratios & One-Hot Encoding
│       └── models/
│           ├── evaluate.py          # Ensemble blending, ROC-AUC & classification report
│           └── train.py             # Stratified K-Fold LightGBM & XGBoost training
├── tests/                           # Unit tests (unittest / pytest compatible)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Pipeline Overview

### 1. Data Cleaning (`credit_risk.data.clean`)
- **Schema validation**: Ensures core numeric columns (`person_age`, `person_income`, `loan_amnt`, `person_emp_length`) are present.
- **Deduplication**: Removes exact duplicate records.
- **Missing Value Handling**: Creates binary missingness indicator flags (`<col>_is_missing`) for `loan_int_rate` and `person_emp_length` before imputing with the median.
- **Outlier Filtering**: Removes physically impossible values (`person_age > 100` or `< 18`, `person_emp_length > 60` or `< 0`).

### 2. Feature Engineering (`credit_risk.features.engineering`)
- `solvency_score`: `person_income / (loan_amnt + 1)`
- `age_to_emp_ratio`: `person_emp_length / person_age`
- **One-Hot Encoding** (`drop_first=True`) on `person_home_ownership`, `loan_intent`, `loan_grade`, and `cb_person_default_on_file`.

### 3. Modeling & Evaluation (`credit_risk.models`)
- **Validation**: 5-Fold `StratifiedKFold` (`random_state=42`) to preserve default class ratios across folds.
- **Imbalance Handling**: `is_unbalance=True` in LightGBM and dynamic `scale_pos_weight` in XGBoost.
- **Ensembling**: Weighted out-of-fold probability blending (0.5 LightGBM + 0.5 XGBoost) evaluated with **ROC-AUC** and business threshold classification reports (default threshold `0.5`, manual underwriter review threshold `0.6`).

## Getting Started

### Installation

```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### Usage

1. Place `credit_risk_dataset.csv` inside `data/raw/`.
2. Run data cleaning and feature generation:

```bash
python scripts/clean_data.py --config configs/config.yaml
```

3. Train the Stratified 5-Fold ensemble and view OOF metrics:

```bash
python scripts/train_model.py --config configs/config.yaml
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
