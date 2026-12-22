"""Anomaly detection model using Isolation Forest trained on normal readings."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score

from src.utils import load_joblib, save_joblib


class AnomalyDetector:
    """Isolation Forest wrapper with validation-calibrated anomaly threshold.

    Output convention:
      - 0 = Normal
      - 1 = Abnormal
    """

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.model_cfg = config["models"]["anomaly_detector"]
        self.feature_names: list[str] = list(config["columns"]["model_features"])
        self.model: IsolationForest | None = None
        self.threshold: float = 0.0
        self.training_time_sec: float = 0.0
        self.best_params: dict[str, Any] = dict(self.model_cfg["params"])
        self.calibration_info: dict[str, Any] = {}

    def anomaly_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Compute anomaly scores where higher values mean more abnormal."""
        if self.model is None:
            raise RuntimeError("AnomalyDetector model is not trained or loaded.")
        X_ordered = X[self.feature_names]
        return -self.model.decision_function(X_ordered)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | np.ndarray | None = None,
    ) -> "AnomalyDetector":
        """Train Isolation Forest on normal records only and calibrate threshold on val."""
        normal_value = int(self.model_cfg.get("normal_class_value", 0))
        y_arr = np.asarray(y_train)
        normal_mask = y_arr == normal_value
        X_normal = X_train.loc[normal_mask, self.feature_names]

        if len(X_normal) == 0:
            raise ValueError("No normal records available to train AnomalyDetector.")

        start = time.perf_counter()
        self.model = IsolationForest(**self.best_params)
        self.model.fit(X_normal)
        self.training_time_sec = float(time.perf_counter() - start)

        if X_val is not None and y_val is not None:
            self.threshold = self.calibrate_threshold(X_val, y_val)
        else:
            # Fallback to the 99th percentile of normal training anomaly scores
            train_scores = self.anomaly_scores(X_normal)
            self.threshold = float(np.percentile(train_scores, 99))
            self.calibration_info = {
                "strategy": "train_normal_p99_fallback",
                "threshold": self.threshold,
            }

        self.logger.info(
            "AnomalyDetector trained | normal_rows=%d | threshold=%.6f | time=%.3fs",
            len(X_normal),
            self.threshold,
            self.training_time_sec,
        )
        return self

    def calibrate_threshold(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series | np.ndarray,
    ) -> float:
        """Select anomaly threshold maximizing F1 score on validation data.

        When normal and abnormal score ranges are cleanly separated, choose the
        midpoint between the highest normal score and lowest abnormal score for
        maximum safety margin.
        """
        scores = self.anomaly_scores(X_val)
        y_true = np.asarray(y_val).astype(int)

        normal_scores = scores[y_true == 0]
        abnormal_scores = scores[y_true == 1]

        if len(normal_scores) > 0 and len(abnormal_scores) > 0:
            max_norm = float(np.max(normal_scores))
            min_abn = float(np.min(abnormal_scores))
            if max_norm < min_abn:
                midpoint = 0.5 * (max_norm + min_abn)
                self.calibration_info = {
                    "strategy": "separable_margin_midpoint",
                    "val_max_normal_score": max_norm,
                    "val_min_abnormal_score": min_abn,
                    "val_f1_at_threshold": 1.0,
                    "threshold": float(midpoint),
                }
                return float(midpoint)

        # General threshold sweep over sorted unique score midpoints
        unique_scores = np.sort(np.unique(scores))
        if len(unique_scores) == 1:
            return float(unique_scores[0])

        candidates = 0.5 * (unique_scores[:-1] + unique_scores[1:])
        best_threshold = float(candidates[0])
        best_f1 = -1.0

        for cand in candidates:
            y_pred = (scores >= cand).astype(int)
            score = float(f1_score(y_true, y_pred, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_threshold = float(cand)

        self.calibration_info = {
            "strategy": "max_f1_validation",
            "val_f1_at_threshold": best_f1,
            "val_max_normal_score": float(np.max(normal_scores)) if len(normal_scores) else None,
            "val_min_abnormal_score": float(np.min(abnormal_scores)) if len(abnormal_scores) else None,
            "threshold": best_threshold,
        }
        return best_threshold

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary anomaly status (0 = Normal, 1 = Abnormal)."""
        scores = self.anomaly_scores(X)
        return (scores >= self.threshold).astype(int)

    def predict_with_score(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return both binary predictions and raw anomaly scores."""
        scores = self.anomaly_scores(X)
        preds = (scores >= self.threshold).astype(int)
        return preds, scores

    def save(self, path: str | Path) -> Path:
        """Persist trained model, threshold, and metadata bundle."""
        artifact = {
            "model": self.model,
            "threshold": float(self.threshold),
            "feature_names": self.feature_names,
            "best_params": self.best_params,
            "calibration_info": self.calibration_info,
            "algorithm": "IsolationForest",
        }
        saved = save_joblib(artifact, path)
        self.logger.info("Saved anomaly model to %s", saved)
        return saved

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> "AnomalyDetector":
        """Load a persisted AnomalyDetector artifact."""
        artifact = load_joblib(path)
        instance = cls(config=config, logger=logger)
        instance.model = artifact["model"]
        instance.threshold = float(artifact["threshold"])
        instance.feature_names = list(artifact.get("feature_names", instance.feature_names))
        instance.best_params = dict(artifact.get("best_params", instance.best_params))
        instance.calibration_info = dict(artifact.get("calibration_info", {}))
        return instance
