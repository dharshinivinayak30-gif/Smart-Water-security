"""End-to-end training pipeline for all four Smart Water ML models."""

from __future__ import annotations

import logging
import platform
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn
import sklearn
import yaml

from src.anomaly_detector import AnomalyDetector
from src.data_loader import WaterDataLoader
from src.fault_classifier import FaultClassifier
from src.feature_engineering import FeatureEngineer
from src.leak_localizer import LeakLocalizer
from src.model_evaluator import ModelEvaluator
from src.preprocessing import WaterPreprocessor
from src.risk_classifier import RiskClassifier
from src.utils import ensure_directories, resolve_path, save_json


class ModelTrainer:
    """Coordinates loading, preprocessing, feature engineering, training, and saving."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.loader = WaterDataLoader(config, logger=self.logger)
        self.preprocessor = WaterPreprocessor(config, logger=self.logger)
        self.feature_engineer = FeatureEngineer(config, logger=self.logger)
        self.evaluator = ModelEvaluator(config, logger=self.logger)

    def prepare_data(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Load raw CSV, preprocess, engineer features, save splits, and return dataframes."""
        paths = self.config["paths"]
        ensure_directories(
            [
                paths["processed_dir"],
                paths["models_dir"],
                paths["reports_dir"],
                paths["figures_dir"],
                paths["logs_dir"],
            ]
        )

        raw_df = self.loader.load_csv()
        dataset_overview = self.loader.summarize_dataset(raw_df)
        clean_df, prep_report = self.preprocessor.preprocess(raw_df)

        # Recompute rolling features from raw readings using exact shared pipeline
        processed_df = self.feature_engineer.transform_batch(clean_df)

        # Log max deviation vs original dataset engineered columns (if present)
        deviation_report: dict[str, float] = {}
        for col in self.config["columns"]["engineered_features"]:
            if col in clean_df.columns:
                orig_vals = clean_df[col].to_numpy(dtype=float)
                comp_vals = processed_df[col].to_numpy(dtype=float)
                deviation_report[col] = float(np.max(np.abs(orig_vals - comp_vals)))
        self.logger.info("Feature formula max abs deviation vs CSV: %s", deviation_report)

        # Save summary and full processed dataset
        self.preprocessor.generate_dataset_summary(
            processed_df, output_path=paths["dataset_summary"]
        )
        processed_df.to_csv(resolve_path(paths["processed_full"]), index=False)

        # Run-grouped stratified split
        train_df, val_df, test_df = self.preprocessor.split_by_run(processed_df)
        train_df.to_csv(resolve_path(paths["train_data"]), index=False)
        val_df.to_csv(resolve_path(paths["val_data"]), index=False)
        test_df.to_csv(resolve_path(paths["test_data"]), index=False)

        info = {
            "dataset_overview": dataset_overview,
            "preprocessing_report": prep_report,
            "feature_formula_max_abs_diff": deviation_report,
        }
        return processed_df, train_df, val_df, test_df, info

    def _library_versions(self) -> dict[str, str]:
        return {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "joblib": joblib.__version__,
            "pyyaml": yaml.__version__,
        }

    def train_all(self, generate_reports: bool = True) -> dict[str, Any]:
        """Execute full training pipeline for all four ML models."""
        paths = self.config["paths"]
        targets = self.config["columns"]["targets"]
        group_col = self.config["split"]["group_column"]

        processed_df, train_df, val_df, test_df, data_info = self.prepare_data()

        X_train = self.feature_engineer.extract_feature_matrix(train_df)
        X_val = self.feature_engineer.extract_feature_matrix(val_df)
        X_test = self.feature_engineer.extract_feature_matrix(test_df)
        train_groups = train_df[group_col]

        # 1. Anomaly Detector (trained ONLY on normal training records)
        anomaly_model = AnomalyDetector(self.config, logger=self.logger)
        anomaly_model.fit(
            X_train=X_train,
            y_train=train_df[targets["anomaly"]],
            X_val=X_val,
            y_val=val_df[targets["anomaly"]],
        )
        anomaly_model.save(paths["anomaly_model"])

        # 2. Fault Classifier
        fault_model = FaultClassifier(self.config, logger=self.logger)
        fault_model.fit(
            X_train=X_train,
            y_train=train_df[targets["fault"]],
            groups=train_groups,
        )
        fault_model.save(paths["fault_model"])

        # 3. Risk Classifier
        risk_model = RiskClassifier(self.config, logger=self.logger)
        risk_model.fit(
            X_train=X_train,
            y_train=train_df[targets["risk"]],
            groups=train_groups,
        )
        risk_model.save(paths["risk_model"])

        # 4. Leak Localizer (trained ONLY on leak records where Leak_Status == 1)
        location_model = LeakLocalizer(self.config, logger=self.logger)
        location_model.fit(
            X_train=X_train,
            y_location=train_df[targets["location"]],
            leak_status=train_df[targets["leak_status"]],
            groups=train_groups,
        )
        location_model.save(paths["location_model"])

        # Evaluate all models on validation and test splits
        models = {
            "anomaly": anomaly_model,
            "fault": fault_model,
            "risk": risk_model,
            "location": location_model,
        }
        eval_results = self.evaluator.evaluate_all(
            models=models,
            val_df=val_df,
            test_df=test_df,
            feature_engineer=self.feature_engineer,
            full_df=processed_df if generate_reports else None,
            generate_figures=generate_reports,
        )

        if generate_reports:
            save_json(eval_results, paths["metrics_file"])
            self.evaluator.save_classification_report_text(
                eval_results, paths["classification_report"]
            )

        training_date = datetime.now(timezone.utc).isoformat()
        feature_names = list(self.config["columns"]["model_features"])
        rolling_window = int(self.config["feature_engineering"]["rolling_window"])
        lib_versions = self._library_versions()

        metadata: dict[str, Any] = {
            "project": self.config["project"]["name"],
            "version": self.config["project"]["version"],
            "training_date_utc": training_date,
            "dataset_split": {
                "train_rows": int(len(train_df)),
                "train_runs": int(train_df[group_col].nunique()),
                "val_rows": int(len(val_df)),
                "val_runs": int(val_df[group_col].nunique()),
                "test_rows": int(len(test_df)),
                "test_runs": int(test_df[group_col].nunique()),
                "train_leak_rows": int(location_model.train_leak_count),
            },
            "input_features": feature_names,
            "excluded_columns": list(self.config["columns"]["excluded_columns"]),
            "rolling_window_size": rolling_window,
            "anomaly_threshold": float(anomaly_model.threshold),
            "library_versions": lib_versions,
            "data_quality": data_info["preprocessing_report"],
            "feature_formula_max_abs_diff": data_info["feature_formula_max_abs_diff"],
            "models": {
                "anomaly_detector": {
                    "model_name": "anomaly_model.pkl",
                    "algorithm": "IsolationForest",
                    "training_date": training_date,
                    "training_dataset_size": int((train_df[targets["anomaly"]] == 0).sum()),
                    "input_features": feature_names,
                    "target_classes": [0, 1],
                    "hyperparameters": anomaly_model.best_params,
                    "anomaly_threshold": float(anomaly_model.threshold),
                    "calibration_info": anomaly_model.calibration_info,
                    "training_time_sec": anomaly_model.training_time_sec,
                    "evaluation_metrics": eval_results["models"]["anomaly_detector"]["test"],
                    "validation_metrics": eval_results["models"]["anomaly_detector"]["validation"],
                },
                "fault_classifier": {
                    "model_name": "fault_model.pkl",
                    "algorithm": "RandomForestClassifier",
                    "training_date": training_date,
                    "training_dataset_size": int(len(train_df)),
                    "input_features": feature_names,
                    "target_classes": fault_model.get_classes(),
                    "hyperparameters": fault_model.best_params,
                    "cv_best_macro_f1": fault_model.cv_best_score,
                    "training_time_sec": fault_model.training_time_sec,
                    "feature_importance": fault_model.get_feature_importance(),
                    "evaluation_metrics": eval_results["models"]["fault_classifier"]["test"],
                    "validation_metrics": eval_results["models"]["fault_classifier"]["validation"],
                },
                "risk_classifier": {
                    "model_name": "risk_model.pkl",
                    "algorithm": "RandomForestClassifier",
                    "training_date": training_date,
                    "training_dataset_size": int(len(train_df)),
                    "input_features": feature_names,
                    "target_classes": risk_model.get_classes(),
                    "hyperparameters": risk_model.best_params,
                    "cv_best_macro_f1": risk_model.cv_best_score,
                    "training_time_sec": risk_model.training_time_sec,
                    "feature_importance": risk_model.get_feature_importance(),
                    "evaluation_metrics": eval_results["models"]["risk_classifier"]["test"],
                    "validation_metrics": eval_results["models"]["risk_classifier"]["validation"],
                },
                "leak_localizer": {
                    "model_name": "location_model.pkl",
                    "algorithm": "RandomForestClassifier",
                    "training_date": training_date,
                    "training_dataset_size": int(location_model.train_leak_count),
                    "input_features": feature_names,
                    "target_classes": location_model.get_classes(),
                    "hyperparameters": location_model.best_params,
                    "cv_best_macro_f1": location_model.cv_best_score,
                    "training_time_sec": location_model.training_time_sec,
                    "feature_importance": location_model.get_feature_importance(),
                    "evaluation_metrics": eval_results["models"]["leak_localizer"]["test"],
                    "validation_metrics": eval_results["models"]["leak_localizer"]["validation"],
                },
            },
        }
        save_json(metadata, paths["metadata_file"])
        self.logger.info("Saved model metadata to %s", resolve_path(paths["metadata_file"]))
        return metadata
