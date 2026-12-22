"""Evaluation CLI entrypoint for already-trained Smart Water ML models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.anomaly_detector import AnomalyDetector
from src.data_loader import WaterDataLoader
from src.fault_classifier import FaultClassifier
from src.feature_engineering import FeatureEngineer
from src.leak_localizer import LeakLocalizer
from src.model_evaluator import ModelEvaluator
from src.preprocessing import WaterPreprocessor
from src.risk_classifier import RiskClassifier
from src.utils import load_config, resolve_path, save_json, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Smart Water ML models and regenerate reports/figures."
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip regenerating matplotlib/seaborn figures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    logger = setup_logging(
        log_file=config["logging"]["log_file"],
        level=config["logging"]["level"],
    )
    paths = config["paths"]

    fe = FeatureEngineer(config, logger=logger)
    evaluator = ModelEvaluator(config, logger=logger)

    val_path = resolve_path(paths["val_data"])
    test_path = resolve_path(paths["test_data"])
    full_path = resolve_path(paths["processed_full"])

    if val_path.exists() and test_path.exists() and full_path.exists():
        val_df = pd.read_csv(val_path, keep_default_na=False)
        test_df = pd.read_csv(test_path, keep_default_na=False)
        full_df = pd.read_csv(full_path, keep_default_na=False)
        # Ensure Leak_Section remains clean strings and numeric columns are numeric
        for frame in (val_df, test_df, full_df):
            frame[config["columns"]["targets"]["location"]] = frame[
                config["columns"]["targets"]["location"]
            ].astype(str)
            frame[config["columns"]["timestamp"]] = pd.to_datetime(
                frame[config["columns"]["timestamp"]], errors="coerce"
            )
    else:
        loader = WaterDataLoader(config, logger=logger)
        preprocessor = WaterPreprocessor(config, logger=logger)
        raw_df = loader.load_csv()
        clean_df, _ = preprocessor.preprocess(raw_df)
        full_df = fe.transform_batch(clean_df)
        _, val_df, test_df = preprocessor.split_by_run(full_df)

    models = {
        "anomaly": AnomalyDetector.load(paths["anomaly_model"], config=config, logger=logger),
        "fault": FaultClassifier.load(paths["fault_model"], config=config, logger=logger),
        "risk": RiskClassifier.load(paths["risk_model"], config=config, logger=logger),
        "location": LeakLocalizer.load(paths["location_model"], config=config, logger=logger),
    }

    results = evaluator.evaluate_all(
        models=models,
        val_df=val_df,
        test_df=test_df,
        feature_engineer=fe,
        full_df=full_df,
        generate_figures=not args.no_figures,
    )
    save_json(results, paths["metrics_file"])
    evaluator.save_classification_report_text(results, paths["classification_report"])

    print("\n" + "=" * 72)
    print("MODEL EVALUATION SUMMARY (HELD-OUT TEST SET)")
    print("=" * 72)
    for model_name, data in results["models"].items():
        tm = data["test"]
        print(
            f"{model_name:<20} | Acc: {tm['accuracy']:.4f} | Prec: {tm['precision']:.4f} | "
            f"Rec: {tm['recall']:.4f} | MacroF1: {tm['macro_f1']:.4f}"
        )
    dl = results["derived_leak_detection_test"]
    print("-" * 72)
    print(
        f"{'derived_leak_status':<20} | Acc: {dl['accuracy']:.4f} | Prec: {dl['precision']:.4f} | "
        f"Rec: {dl['recall']:.4f} | F1: {dl['f1_score']:.4f}"
    )
    print("=" * 72)
    print(f"Metrics saved -> {resolve_path(paths['metrics_file'])}")
    print(f"Report saved  -> {resolve_path(paths['classification_report'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
