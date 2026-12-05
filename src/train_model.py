"""Entraînement en validation croisée (LightGBM + XGBoost) et évaluation."""

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import N_SPLITS, RANDOM_STATE, TARGET_COL, THRESHOLD, WEIGHT_LGB, WEIGHT_XGB


def blend_predictions(preds_lgb, preds_xgb, weight_lgb=WEIGHT_LGB, weight_xgb=WEIGHT_XGB):
    """Combine les probabilités prédites par LightGBM et XGBoost."""
    return (preds_lgb * weight_lgb) + (preds_xgb * weight_xgb)


def train_and_evaluate(df):
    """Entraîne LightGBM et XGBoost sur 5 folds stratifiés et affiche les scores ROC-AUC."""
    import lightgbm as lgb
    from xgboost import XGBClassifier

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))

    print(f"Entraînement LightGBM & XGBoost ({N_SPLITS}-Fold Stratified CV)...\n")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        # 1. Modèle LightGBM
        model_lgb = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        model_lgb.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]

        # 2. Modèle XGBoost
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        model_xgb = XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="auc",
            early_stopping_rounds=50,
        )
        model_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]

        auc_lgb = roc_auc_score(y_val, oof_lgb[val_idx])
        auc_xgb = roc_auc_score(y_val, oof_xgb[val_idx])
        print(f"Fold {fold} | LightGBM AUC: {auc_lgb:.4f} | XGBoost AUC: {auc_xgb:.4f}")

    # 3. Moyenne pondérée (Blending) et rapport final
    final_preds = blend_predictions(oof_lgb, oof_xgb)
    print("\n--- Résultats globaux (ROC-AUC) ---")
    print(f"LightGBM OOF AUC : {roc_auc_score(y, oof_lgb):.4f}")
    print(f"XGBoost OOF AUC  : {roc_auc_score(y, oof_xgb):.4f}")
    print(f"Ensemble OOF AUC : {roc_auc_score(y, final_preds):.4f}")

    y_pred_class = (final_preds > THRESHOLD).astype(int)
    print("\n--- Rapport de classification ---")
    print(classification_report(y, y_pred_class))
