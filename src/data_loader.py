"""Dataset loading and schema validation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import resolve_path

_TRUE_MISSING_TOKENS = {"", "na", "n/a", "null", "nan", "inf", "-inf"}


class WaterDataLoader:
    """Loads and validates raw smart water infrastructure CSV datasets."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.cols_cfg = config["columns"]
        self.required_columns = self._collect_required_columns()

    def _collect_required_columns(self) -> list[str]:
        cols: list[str] = [
            self.cols_cfg["timestamp"],
            self.cols_cfg["run_id"],
        ]
        cols.extend(self.cols_cfg["raw_features"])
        cols.extend(self.cols_cfg["engineered_features"])
        cols.extend(self.cols_cfg["targets"].values())
        cols.extend(self.cols_cfg.get("metadata_columns", []))
        # Preserve order while deduplicating
        return list(dict.fromkeys(cols))

    def load_csv(self, csv_path: str | Path | None = None) -> pd.DataFrame:
        """Load dataset CSV while preserving the literal string 'None' in Leak_Section."""
        target = resolve_path(csv_path or self.config["paths"]["raw_data"])
        if not target.exists():
            raise FileNotFoundError(f"Dataset file not found: {target}")

        try:
            # Use keep_default_na=False so literal "None" in Leak_Section is preserved.
            df = pd.read_csv(target, keep_default_na=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to read CSV file {target}: {exc}") from exc

        self.validate_columns(df)
        df = self._normalize_missing_and_types(df)
        self.logger.info(
            "Loaded dataset from %s | shape=%s | runs=%s",
            target.name,
            df.shape,
            df[self.cols_cfg["run_id"]].nunique() if self.cols_cfg["run_id"] in df.columns else "N/A",
        )
        return df

    def load_inference_csv(self, csv_path: str | Path) -> pd.DataFrame:
        """Load a CSV containing at least the four raw sensor columns for batch inference."""
        target = resolve_path(csv_path)
        if not target.exists():
            raise FileNotFoundError(f"Inference CSV file not found: {target}")
        df = pd.read_csv(target, keep_default_na=False)
        raw_cols = self.cols_cfg["raw_features"]
        missing = [c for c in raw_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Inference CSV missing required raw sensor columns: {missing}")
        for col in raw_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def validate_columns(self, df: pd.DataFrame, required: list[str] | None = None) -> None:
        """Validate that all required columns exist in the dataframe."""
        expected = required if required is not None else self.required_columns
        missing = [col for col in expected if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

    def _normalize_missing_and_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert true missing tokens to NaN while preserving 'None' in Leak_Section."""
        clean = df.copy()
        location_col = self.cols_cfg["targets"]["location"]
        numeric_cols = (
            self.cols_cfg["raw_features"]
            + self.cols_cfg["engineered_features"]
            + [
                self.cols_cfg["targets"]["anomaly"],
                self.cols_cfg["targets"]["leak_status"],
            ]
        )

        # Strip whitespace on string-like columns and convert true missing tokens
        for col in clean.columns:
            if col in numeric_cols:
                series = clean[col].astype(str).str.strip()
                series = series.where(~series.str.lower().isin(_TRUE_MISSING_TOKENS), np.nan)
                clean[col] = pd.to_numeric(series, errors="coerce")
            elif col == location_col:
                series = clean[col].astype(str).str.strip()
                series = series.where(~series.str.lower().isin(_TRUE_MISSING_TOKENS), np.nan)
                clean[col] = series.fillna(self.config["labels"]["no_leak_label"])
            elif col == "Source_Row_ID":
                clean[col] = pd.to_numeric(clean[col], errors="coerce")
            else:
                series = clean[col].astype(str).str.strip()
                clean[col] = series.where(~series.str.lower().isin(_TRUE_MISSING_TOKENS), np.nan)

        # Ensure integer targets where non-missing
        for int_col in [
            self.cols_cfg["targets"]["anomaly"],
            self.cols_cfg["targets"]["leak_status"],
            "Tank_Low_Switch",
        ]:
            if int_col in clean.columns and clean[int_col].isna().sum() == 0:
                clean[int_col] = clean[int_col].astype(int)

        return clean

    def summarize_dataset(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return structured metadata and quality summary for a loaded dataframe."""
        ts_col = self.cols_cfg["timestamp"]
        run_col = self.cols_cfg["run_id"]
        targets = self.cols_cfg["targets"]
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")

        summary: dict[str, Any] = {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "num_runs": int(df[run_col].nunique()) if run_col in df.columns else 0,
            "rows_per_run": (
                df[run_col].value_counts().value_counts().to_dict()
                if run_col in df.columns
                else {}
            ),
            "time_range": {
                "start": str(parsed_ts.min()) if parsed_ts.notna().any() else None,
                "end": str(parsed_ts.max()) if parsed_ts.notna().any() else None,
            },
            "class_distributions": {},
        }

        for key, col in targets.items():
            if col in df.columns:
                counts = df[col].value_counts(dropna=False).to_dict()
                summary["class_distributions"][col] = {
                    str(k): int(v) for k, v in counts.items()
                }
        return summary
