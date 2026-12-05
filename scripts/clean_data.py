"""CLI entrypoint to clean raw credit risk data and generate engineered features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config import load_config
from credit_risk.pipeline import run_cleaning_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean raw credit risk dataset.")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    report = run_cleaning_pipeline(config=config, input_path=args.input_path)

    print("Data cleaning completed:")
    print(f"  Initial rows:       {report.initial_rows}")
    print(f"  Duplicates removed: {report.duplicates_removed}")
    print(f"  Outliers removed:   {report.outliers_removed}")
    print(f"  Final rows:         {report.final_rows}")
    print(f"  Imputed medians:    {report.imputed_medians}")
    print(f"  Cleaned CSV saved:  {config.data.processed_path}")
    print(f"  Features CSV saved: {config.data.features_path}")


if __name__ == "__main__":
    main()
