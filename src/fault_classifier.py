"""Pipeline fault classification model using Random Forest."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from src.utils import load_joblib, save_joblib


class FaultClassifier:
    """Random Forest classifier predicting pipeline Fault_Type."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.model_cfg = config["models"]["fault_classifier"]
        self.feature_names: list[str] = list(config["columns"]["model_features"])
        self.classes: list[str] = list(config["labels"]["fault_classes"])
        self.random_state: int = int(config["project"]["random_state"])
        self.model: RandomForestClassifier | None = None
        self.best_params: dict[str, Any] = dict(self.model_cfg["base_params"])
        self.cv_best_score: float | None = None
        self.training_time_sec: float = 0.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray | None = None,
    ) -> "FaultClassifier":
        """Train and tune Random Forest using group-aware cross-validation."""
        X_ordered = X_train[self.feature_names]
        y_series = pd.Series(y_train).astype(str)
        tuning_cfg = self.model_cfg.get("tuning", {})
        base_params = dict(self.model_cfg["base_params"])

        start = time.perf_counter()
        if tuning_cfg.get("enabled", False) and groups is not None:
            unique_groups = int(pd.Series(groups).nunique())
            n_splits = min(int(tuning_cfg.get("cv_splits", 4)), unique_groups)
            if n_splits >= 2:
                cv = GroupKFold(n_splits=n_splits)
                search = RandomizedSearchCV(
                    estimator=RandomForestClassifier(**base_params),
                    param_distributions=tuning_cfg["param_distributions"],
                    n_iter=int(tuning_cfg.get("n_iter", 20)),
                    scoring=tuning_cfg.get("scoring", "f1_macro"),
                    cv=cv,
                    random_state=self.random_state,
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_ordered, y_series, groups=groups)
                self.model = search.best_estimator_
                self.best_params = {**base_params, **search.best_params_}
                self.cv_best_score = float(search.best_score_)
            else:
                self.model = RandomForestClassifier(**base_params)
                self.model.fit(X_ordered, y_series)
        else:
            self.model = RandomForestClassifier(**base_params)
            self.model.fit(X_ordered, y_series)

        self.training_time_sec = float(time.perf_counter() - start)
        self.logger.info(
            "FaultClassifier trained | cv_f1_macro=%s | best_params=%s | time=%.3fs",
            f"{self.cv_best_score:.4f}" if self.cv_best_score is not None else "N/A",
            self.best_params,
            self.training_time_sec,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict Fault_Type labels."""
        if self.model is None:
            raise RuntimeError("FaultClassifier model is not trained or loaded.")
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probability distribution."""
        if self.model is None:
            raise RuntimeError("FaultClassifier model is not trained or loaded.")
        return self.model.predict_proba(X[self.feature_names])

    def get_classes(self) -> list[str]:
        """Return ordered class labels from the fitted estimator."""
        if self.model is None:
            return self.classes
        return [str(c) for c in self.model.classes_]

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importances sorted descending."""
        if self.model is None:
            raise RuntimeError("FaultClassifier model is not trained or loaded.")
        pairs = zip(self.feature_names, self.model.feature_importances_)
        return {k: float(v) for k, v in sorted(pairs, key=lambda x: x[1], reverse=True)}

    def save(self, path: str | Path) -> Path:
        """Persist trained FaultClassifier model."""
        artifact = {
            "model": self.model,
            "feature_names": self.feature_names,
            "classes": self.get_classes(),
            "best_params": self.best_params,
            "cv_best_score": self.cv_best_score,
            "algorithm": "RandomForestClassifier",
        }
        saved = save_joblib(artifact, path)
        self.logger.info("Saved fault model to %s", saved)
        return saved

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> "FaultClassifier":
        """Load a persisted FaultClassifier artifact."""
        artifact = load_joblib(path)
        instance = cls(config=config, logger=logger)
        instance.model = artifact["model"]
        instance.feature_names = list(artifact.get("feature_names", instance.feature_names))
        instance.classes = list(artifact.get("classes", instance.classes))
        instance.best_params = dict(artifact.get("best_params", instance.best_params))
        instance.cv_best_score = artifact.get("cv_best_score")
        return instance
