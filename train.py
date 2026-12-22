"""Training CLI entrypoint for Smart Water Infrastructure Management System."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_trainer import ModelTrainer
from src.utils import load_config, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train all four Smart Water ML models and generate evaluation artifacts."
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--skip-reports",
        action="store_true",
        help="Skip generating figures and text reports during training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(
        log_file=config["logging"]["log_file"],
        level=config["logging"]["level"],
    )

    logger.info("Starting Smart Water ML training pipeline...")
    trainer = ModelTrainer(config=config, logger=logger)
    metadata = trainer.train_all(generate_reports=not args.skip_reports)

    print("\n" + "=" * 68)
    print("TRAINING COMPLETE - MODEL PERFORMANCE SUMMARY (TEST SET)")
    print("=" * 68)
    for key, info in metadata["models"].items():
        m = info["evaluation_metrics"]
        print(
            f"{key:<20} | Acc: {m['accuracy']:.4f} | Macro F1: {m['macro_f1']:.4f} | "
            f"FPR: {m['false_positive_rate']:.4f} | FNR: {m['false_negative_rate']:.4f} | "
            f"n={m['samples']}"
        )
    print("=" * 68)
    print(f"Saved models   -> {PROJECT_ROOT / config['paths']['models_dir']}")
    print(f"Saved metadata -> {PROJECT_ROOT / config['paths']['metadata_file']}")
    if not args.skip_reports:
        print(f"Saved reports  -> {PROJECT_ROOT / config['paths']['reports_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
