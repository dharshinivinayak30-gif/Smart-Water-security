"""Probable leak location model trained exclusively on leak records."""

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


class LeakLocalizer:
    """Random Forest classifier predicting probable Leak_Section when a leak occurs."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.model_cfg = config["models"]["leak_localizer"]
        self.feature_names: list[str] = list(config["columns"]["model_features"])
        self.classes: list[str] = list(config["labels"]["location_classes"])
        self.no_leak_label: str = str(config["labels"]["no_leak_label"])
        self.random_state: int = int(config["project"]["random_state"])
        self.model: RandomForestClassifier | None = None
        self.best_params: dict[str, Any] = dict(self.model_cfg["base_params"])
        self.cv_best_score: float | None = None
        self.training_time_sec: float = 0.0
        self.train_leak_count: int = 0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_location: pd.Series | np.ndarray,
        leak_status: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray | None = None,
    ) -> "LeakLocalizer":
        """Train solely on records where Leak_Status == 1."""
        leak_mask = np.asarray(leak_status).astype(int) == 1
        X_leak = X_train.loc[leak_mask, self.feature_names]
        y_leak = pd.Series(np.asarray(y_location)[leak_mask]).astype(str)

        if len(X_leak) == 0:
            raise ValueError("No leak records (Leak_Status == 1) available to train LeakLocalizer.")
        if self.no_leak_label in set(y_leak):
            valid_mask = y_leak != self.no_leak_label
            X_leak = X_leak.loc[valid_mask.values]
            y_leak = y_leak.loc[valid_mask].reset_index(drop=True)

        self.train_leak_count = int(len(X_leak))
        groups_leak = np.asarray(groups)[leak_mask] if groups is not None else None
        tuning_cfg = self.model_cfg.get("tuning", {})
        base_params = dict(self.model_cfg["base_params"])

        start = time.perf_counter()
        if tuning_cfg.get("enabled", False) and groups_leak is not None:
            unique_groups = int(pd.Series(groups_leak).nunique())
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
                search.fit(X_leak, y_leak, groups=groups_leak)
                self.model = search.best_estimator_
                self.best_params = {**base_params, **search.best_params_}
                self.cv_best_score = float(search.best_score_)
            else:
                self.model = RandomForestClassifier(**base_params)
                self.model.fit(X_leak, y_leak)
        else:
            self.model = RandomForestClassifier(**base_params)
            self.model.fit(X_leak, y_leak)

        self.training_time_sec = float(time.perf_counter() - start)
        self.logger.info(
            "LeakLocalizer trained | leak_rows=%d | cv_f1_macro=%s | best_params=%s | time=%.3fs",
            self.train_leak_count,
            f"{self.cv_best_score:.4f}" if self.cv_best_score is not None else "N/A",
            self.best_params,
            self.training_time_sec,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probable Leak_Section for leak records."""
        if self.model is None:
            raise RuntimeError("LeakLocalizer model is not trained or loaded.")
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict section probability distribution."""
        if self.model is None:
            raise RuntimeError("LeakLocalizer model is not trained or loaded.")
        return self.model.predict_proba(X[self.feature_names])

    def predict_if_leak(self, X: pd.DataFrame, leak_status: int) -> tuple[str, float | None]:
        """Execute localization only when leak_status == 1; otherwise return 'None'."""
        if int(leak_status) != 1:
            return self.no_leak_label, None
        probs = self.predict_proba(X)[0]
        classes = self.get_classes()
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx])

    def get_classes(self) -> list[str]:
        """Return ordered class labels from the fitted estimator."""
        if self.model is None:
            return self.classes
        return [str(c) for c in self.model.classes_]

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importances sorted descending."""
        if self.model is None:
            raise RuntimeError("LeakLocalizer model is not trained or loaded.")
        pairs = zip(self.feature_names, self.model.feature_importances_)
        return {k: float(v) for k, v in sorted(pairs, key=lambda x: x[1], reverse=True)}

    def save(self, path: str | Path) -> Path:
        """Persist trained LeakLocalizer model."""
        artifact = {
            "model": self.model,
            "feature_names": self.feature_names,
            "classes": self.get_classes(),
            "best_params": self.best_params,
            "cv_best_score": self.cv_best_score,
            "train_leak_count": self.train_leak_count,
            "algorithm": "RandomForestClassifier",
        }
        saved = save_joblib(artifact, path)
        self.logger.info("Saved location model to %s", saved)
        return saved

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> "LeakLocalizer":
        """Load a persisted LeakLocalizer artifact."""
        artifact = load_joblib(path)
        instance = cls(config=config, logger=logger)
        instance.model = artifact["model"]
        instance.feature_names = list(artifact.get("feature_names", instance.feature_names))
        instance.classes = list(artifact.get("classes", instance.classes))
        instance.best_params = dict(artifact.get("best_params", instance.best_params))
        instance.cv_best_score = artifact.get("cv_best_score")
        instance.train_leak_count = int(artifact.get("train_leak_count", 0))
        return instance
