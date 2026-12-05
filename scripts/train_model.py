"""CLI entrypoint to run the end-to-end credit risk training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.pipeline import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM + XGBoost credit risk ensemble.")
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--input-path",
        default=None,
        help="Optional override path to raw CSV dataset.",
    )
    parser.add_argument(
        "--no-save-models",
        action="store_true",
        help="Skip saving trained fold models to disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report, artifacts = run_training_pipeline(
        config_path=args.config,
        input_path=args.input_path,
        save_models=not args.no_save_models,
    )

    print(f"Cleaned dataset rows: {report.final_rows} (removed {report.outliers_removed} outliers)")
    print("\n--- Per-Fold ROC-AUC ---")
    for score in artifacts.fold_scores:
        print(
            f"Fold {int(score['fold'])} | "
            f"LightGBM AUC: {score['lgb_auc']:.4f} | "
            f"XGBoost AUC: {score['xgb_auc']:.4f}"
        )

    print("\n--- Overall CV ROC-AUC ---")
    print(f"LightGBM OOF AUC: {artifacts.summary.lgb_oof_auc:.4f}")
    print(f"XGBoost OOF AUC:  {artifacts.summary.xgb_oof_auc:.4f}")
    print(f"Blended OOF AUC:  {artifacts.summary.blend_oof_auc:.4f}")
    print(f"\n--- Business Classification Report (threshold={artifacts.summary.threshold}) ---")
    print(artifacts.summary.classification_report_text)


if __name__ == "__main__":
    main()
