"""Real-time prediction engine for Smart Water Infrastructure Management."""

from __future__ import annotations

import json
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.anomaly_detector import AnomalyDetector
from src.fault_classifier import FaultClassifier
from src.feature_engineering import FeatureEngineer
from src.leak_localizer import LeakLocalizer
from src.recommendations import MaintenanceRecommender
from src.risk_classifier import RiskClassifier
from src.utils import derive_leak_status_from_fault, load_config, load_json


class SmartWaterPredictor:
    """Stateful real-time inference engine maintaining a 5-reading rolling buffer."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str = "config/config.yaml",
        auto_load: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config if config is not None else load_config(config_path)
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.feature_engineer = FeatureEngineer(self.config, logger=self.logger)
        self.recommender = MaintenanceRecommender()
        self.window_size: int = int(self.config["feature_engineering"]["rolling_window"])
        self.buffer: deque[dict[str, Any]] = deque(maxlen=self.window_size)

        self.anomaly_model: AnomalyDetector | None = None
        self.fault_model: FaultClassifier | None = None
        self.risk_model: RiskClassifier | None = None
        self.location_model: LeakLocalizer | None = None
        self.metadata: dict[str, Any] = {}
        self.models_loaded: bool = False

        if auto_load:
            self.load_models()

    def load_models(self) -> None:
        """Load all four trained ML model artifacts and metadata."""
        paths = self.config["paths"]
        self.anomaly_model = AnomalyDetector.load(
            paths["anomaly_model"], config=self.config, logger=self.logger
        )
        self.fault_model = FaultClassifier.load(
            paths["fault_model"], config=self.config, logger=self.logger
        )
        self.risk_model = RiskClassifier.load(
            paths["risk_model"], config=self.config, logger=self.logger
        )
        self.location_model = LeakLocalizer.load(
            paths["location_model"], config=self.config, logger=self.logger
        )
        try:
            self.metadata = load_json(paths["metadata_file"])
        except FileNotFoundError:
            self.metadata = {}
        self.models_loaded = True
        self.logger.info("SmartWaterPredictor loaded all four ML models successfully.")

    def _ensure_loaded(self) -> None:
        if not self.models_loaded:
            self.load_models()

    def validate_input(self, sensor_reading: dict[str, Any]) -> dict[str, Any]:
        """Validate raw sensor reading values and auto-generate timestamp if omitted."""
        if not isinstance(sensor_reading, dict):
            raise ValueError("Sensor reading must be a dictionary.")

        raw_cols = self.config["columns"]["raw_features"]
        missing = [c for c in raw_cols if c not in sensor_reading]
        if missing:
            raise ValueError(f"Missing required sensor fields: {missing}")

        bounds_cfg = self.config["sensor_validation"]
        validated: dict[str, Any] = {}

        for col in raw_cols:
            value = sensor_reading[col]
            if value is None or isinstance(value, bool) and col != "Tank_Low_Switch":
                raise ValueError(f"Invalid value for '{col}': {value!r}")
            try:
                num_val = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Sensor field '{col}' must be numeric, got {value!r}") from exc

            if not np.isfinite(num_val):
                raise ValueError(f"Sensor field '{col}' must be finite, got {value!r}")

            rule = bounds_cfg.get(col, {})
            if "allowed_values" in rule:
                if num_val not in [0.0, 1.0]:
                    raise ValueError(
                        f"Sensor field '{col}' must be one of {rule['allowed_values']}, got {value!r}"
                    )
                validated[col] = int(num_val)
            else:
                low = float(rule.get("min", -np.inf))
                high = float(rule.get("max", np.inf))
                if num_val < low or num_val > high:
                    raise ValueError(
                        f"Sensor field '{col}'={num_val} outside valid physical range [{low}, {high}]"
                    )
                validated[col] = num_val

        timestamp = sensor_reading.get("Timestamp")
        if timestamp is None or str(timestamp).strip() == "":
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        validated["Timestamp"] = str(timestamp)
        return validated

    def update_buffer(self, validated_reading: dict[str, Any]) -> None:
        """Append a validated sensor reading to the rolling history buffer."""
        self.buffer.append(validated_reading)

    def calculate_features(self) -> pd.DataFrame:
        """Compute the 8-feature vector from the rolling buffer."""
        return self.feature_engineer.compute_from_buffer(self.buffer)

    def detect_anomaly(self, features: pd.DataFrame) -> tuple[int, float]:
        """Run Isolation Forest anomaly detection and return (status, score)."""
        self._ensure_loaded()
        assert self.anomaly_model is not None
        preds, scores = self.anomaly_model.predict_with_score(features)
        return int(preds[0]), float(scores[0])

    def classify_fault(self, features: pd.DataFrame) -> tuple[str, float]:
        """Run Random Forest fault classification and return (fault_type, confidence)."""
        self._ensure_loaded()
        assert self.fault_model is not None
        probs = self.fault_model.predict_proba(features)[0]
        classes = self.fault_model.get_classes()
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx])

    def predict_risk(self, features: pd.DataFrame) -> tuple[str, float]:
        """Run Random Forest risk level prediction and return (risk_level, confidence)."""
        self._ensure_loaded()
        assert self.risk_model is not None
        probs = self.risk_model.predict_proba(features)[0]
        classes = self.risk_model.get_classes()
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx])

    def detect_leak(self, fault_type: str) -> int:
        """Derive binary Leak_Status from predicted Fault_Type."""
        return derive_leak_status_from_fault(
            fault_type, mapping=self.config["labels"]["leak_fault_mapping"]
        )

    def predict_location(self, features: pd.DataFrame, leak_status: int) -> tuple[str, float | None]:
        """Predict probable leak section only when a leak is detected."""
        self._ensure_loaded()
        assert self.location_model is not None
        return self.location_model.predict_if_leak(features, leak_status)

    def generate_recommendation(
        self,
        fault_type: str,
        risk_level: str,
        leak_section: str,
        anomaly_status: int,
    ) -> tuple[str, str]:
        """Return (system_status, maintenance_action) from rule-based recommender."""
        system_status = self.recommender.determine_system_status(
            anomaly_status=anomaly_status,
            fault_type=fault_type,
            risk_level=risk_level,
        )
        action = self.recommender.recommend(
            fault_type=fault_type,
            risk_level=risk_level,
            leak_section=leak_section,
            anomaly_status=anomaly_status,
        )
        return system_status, action

    def predict(
        self,
        sensor_reading: dict[str, Any] | str,
        as_json: bool = False,
    ) -> dict[str, Any] | str:
        """Execute full end-to-end real-time prediction for one sensor reading."""
        self._ensure_loaded()

        if isinstance(sensor_reading, str):
            try:
                sensor_dict = json.loads(sensor_reading)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON input: {exc}") from exc
        else:
            sensor_dict = sensor_reading

        validated = self.validate_input(sensor_dict)
        self.update_buffer(validated)
        features = self.calculate_features()

        anomaly_status, anomaly_score = self.detect_anomaly(features)
        fault_type, fault_conf = self.classify_fault(features)
        risk_level, risk_conf = self.predict_risk(features)
        leak_status = self.detect_leak(fault_type)
        leak_section, loc_conf = self.predict_location(features, leak_status)
        system_status, maintenance_action = self.generate_recommendation(
            fault_type=fault_type,
            risk_level=risk_level,
            leak_section=leak_section,
            anomaly_status=anomaly_status,
        )

        result: dict[str, Any] = {
            "timestamp": validated["Timestamp"],
            "system_status": system_status,
            "anomaly_status": anomaly_status,
            "anomaly_score": round(anomaly_score, 4),
            "fault_type": fault_type,
            "leak_status": leak_status,
            "risk_level": risk_level,
            "leak_section": leak_section,
            "fault_confidence": round(fault_conf, 4),
            "risk_confidence": round(risk_conf, 4),
            "location_confidence": round(loc_conf, 4) if loc_conf is not None else None,
            "maintenance_action": maintenance_action,
            "buffer_size": len(self.buffer),
            "engineered_features": {
                col: round(float(features.iloc[0][col]), 4)
                for col in self.config["columns"]["engineered_features"]
            },
        }
        if as_json:
            return json.dumps(result, indent=2)
        return result

    def reset_buffer(self) -> None:
        """Clear the rolling history buffer (e.g., between experimental runs)."""
        self.buffer.clear()
        self.logger.info("Sensor rolling buffer cleared.")
