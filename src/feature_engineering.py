"""Shared feature engineering for both batch training and real-time inference."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Computes rolling sensor statistics identically for batch and streaming data.

    Engineered features:
      - Flow_Rolling_Mean_L_min (window=5, min_periods=1)
      - Pressure_Rolling_Mean_bar (window=5, min_periods=1)
      - Vibration_Rolling_Std_g (window=5, min_periods=1, ddof=0)
      - Pressure_Change_bar (current - previous pressure; 0.0 for first reading)
    """

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.cols_cfg = config["columns"]
        fe_cfg = config["feature_engineering"]

        self.window: int = int(fe_cfg["rolling_window"])
        self.min_periods: int = int(fe_cfg["min_periods"])
        self.std_ddof: int = int(fe_cfg["std_ddof"])
        self.pressure_change_fill: float = float(fe_cfg["pressure_change_fill"])

        self.raw_features: list[str] = list(self.cols_cfg["raw_features"])
        self.engineered_features: list[str] = list(self.cols_cfg["engineered_features"])
        self.model_features: list[str] = list(self.cols_cfg["model_features"])
        self.excluded_columns: set[str] = set(self.cols_cfg["excluded_columns"])
        self._assert_no_leakage(self.model_features)

    def _assert_no_leakage(self, feature_columns: list[str]) -> None:
        leaked = sorted(self.excluded_columns.intersection(feature_columns))
        if leaked:
            raise ValueError(f"Data leakage detected! Excluded columns in features: {leaked}")

    def transform_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling features per Run_ID in chronological order.

        If Run_ID is absent (e.g. a single inference CSV), all rows are treated
        as a single chronological sequence.
        """
        result = df.copy()
        missing_raw = [c for c in self.raw_features if c not in result.columns]
        if missing_raw:
            raise ValueError(f"Missing raw sensor columns for feature engineering: {missing_raw}")

        run_col = self.cols_cfg["run_id"]
        ts_col = self.cols_cfg["timestamp"]

        has_run = run_col in result.columns
        has_ts = ts_col in result.columns

        if has_ts:
            result[ts_col] = pd.to_datetime(result[ts_col], errors="coerce")

        if has_run and has_ts:
            result = result.sort_values([run_col, ts_col]).reset_index(drop=True)
        elif has_run:
            result = result.sort_values([run_col]).reset_index(drop=True)
        elif has_ts:
            result = result.sort_values([ts_col]).reset_index(drop=True)
        else:
            result = result.reset_index(drop=True)

        group_series = result[run_col] if has_run else pd.Series("__single_run__", index=result.index)
        grouped = result.groupby(group_series, sort=False)

        result["Flow_Rolling_Mean_L_min"] = grouped["Flow_Rate_L_min"].transform(
            lambda s: s.rolling(window=self.window, min_periods=self.min_periods).mean()
        )
        result["Pressure_Rolling_Mean_bar"] = grouped["Pressure_bar"].transform(
            lambda s: s.rolling(window=self.window, min_periods=self.min_periods).mean()
        )
        result["Vibration_Rolling_Std_g"] = grouped["Vibration_g"].transform(
            lambda s: s.rolling(window=self.window, min_periods=self.min_periods).std(
                ddof=self.std_ddof
            )
        )
        result["Pressure_Change_bar"] = (
            grouped["Pressure_bar"].diff().fillna(self.pressure_change_fill)
        )

        # Ensure numeric stability with zero NaNs when window has length 1
        result["Vibration_Rolling_Std_g"] = result["Vibration_Rolling_Std_g"].fillna(0.0)
        return result

    def compute_from_buffer(self, buffer: deque[dict[str, float]] | list[dict[str, float]]) -> pd.DataFrame:
        """Compute the exact same engineered features for the latest reading in a rolling buffer."""
        if not buffer:
            raise ValueError("Sensor buffer is empty; cannot compute features.")

        window_slice = list(buffer)[-self.window :]
        buffer_df = pd.DataFrame(window_slice)[self.raw_features].copy()
        buffer_df[self.cols_cfg["run_id"]] = "__live_buffer__"
        engineered_df = self.transform_batch(buffer_df)
        latest_row = engineered_df.iloc[[-1]][self.model_features].reset_index(drop=True)
        self._assert_no_leakage(list(latest_row.columns))
        return latest_row

    def extract_feature_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return strictly the configured model input features (no leakage columns)."""
        missing = [c for c in self.model_features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing model feature columns: {missing}")
        self._assert_no_leakage(self.model_features)
        return df[self.model_features].copy()
