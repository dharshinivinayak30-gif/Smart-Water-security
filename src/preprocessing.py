"""Preprocessing, sensor validation, run-grouped splitting, and summary exports."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import resolve_path


class WaterPreprocessor:
    """Handles dataset cleaning, validation, chronological sorting, and group splitting."""

    def __init__(
        self,
        config: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("SmartWaterML")
        self.cols_cfg = config["columns"]
        self.validation_cfg = config["sensor_validation"]
        self.split_cfg = config["split"]

    def validate_sensor_ranges(self, df: pd.DataFrame) -> dict[str, int]:
        """Check sensor values against configured physical bounds without dropping faults."""
        issues: dict[str, int] = {}
        for col, bounds in self.validation_cfg.items():
            if col not in df.columns:
                continue
            series = df[col]
            if "allowed_values" in bounds:
                invalid_mask = ~series.isin(bounds["allowed_values"]) & series.notna()
            else:
                low = bounds.get("min", -np.inf)
                high = bounds.get("max", np.inf)
                invalid_mask = ((series < low) | (series > high)) & series.notna()
            count = int(invalid_mask.sum())
            if count > 0:
                self.logger.warning("Sensor range warning: %s has %d out-of-range rows", col, count)
            issues[col] = count
        return issues

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values safely without altering valid 'None' Leak_Section strings."""
        cleaned = df.copy()
        location_col = self.cols_cfg["targets"]["location"]
        if location_col in cleaned.columns:
            cleaned[location_col] = (
                cleaned[location_col]
                .fillna(self.config["labels"]["no_leak_label"])
                .astype(str)
                .str.strip()
            )
            cleaned.loc[cleaned[location_col] == "", location_col] = self.config["labels"][
                "no_leak_label"
            ]

        # Numeric sensor columns: fill rare missing values with per-run median, then global median.
        run_col = self.cols_cfg["run_id"]
        numeric_cols = self.cols_cfg["raw_features"] + self.cols_cfg["engineered_features"]
        for col in numeric_cols:
            if col not in cleaned.columns:
                continue
            missing_before = int(cleaned[col].isna().sum())
            if missing_before > 0:
                if col == "Tank_Low_Switch":
                    global_mode = cleaned[col].mode()
                    fill_val = int(global_mode.iloc[0]) if not global_mode.empty else 0
                    cleaned[col] = cleaned[col].fillna(fill_val).astype(int)
                else:
                    if run_col in cleaned.columns:
                        cleaned[col] = cleaned[col].fillna(
                            cleaned.groupby(run_col)[col].transform("median")
                        )
                    cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                self.logger.info(
                    "Imputed %d missing values in column '%s'", missing_before, col
                )
        return cleaned

    def preprocess(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Run full preprocessing pipeline while preserving genuine fault outliers."""
        work = df.copy()
        ts_col = self.cols_cfg["timestamp"]
        run_col = self.cols_cfg["run_id"]

        report: dict[str, Any] = {
            "initial_rows": int(len(work)),
            "missing_before": {c: int(v) for c, v in work.isna().sum().items() if v > 0},
        }

        # Convert timestamps
        if ts_col in work.columns:
            work[ts_col] = pd.to_datetime(work[ts_col], errors="coerce")
            invalid_ts = int(work[ts_col].isna().sum())
            if invalid_ts > 0:
                raise ValueError(f"Found {invalid_ts} invalid timestamps in '{ts_col}'")

        # Check and remove exact duplicates only (never drop fault outliers)
        dup_count = int(work.duplicated().sum())
        report["duplicates_found"] = dup_count
        if dup_count > 0:
            work = work.drop_duplicates().reset_index(drop=True)
            self.logger.info("Removed %d exact duplicate rows", dup_count)

        # Handle missing values
        work = self.handle_missing_values(work)

        # Validate sensor values against physical bounds (report only, keep fault readings)
        report["sensor_range_violations"] = self.validate_sensor_ranges(work)

        # Ensure Tank_Low_Switch and binary targets are integers
        for int_col in [
            "Tank_Low_Switch",
            self.cols_cfg["targets"]["anomaly"],
            self.cols_cfg["targets"]["leak_status"],
        ]:
            if int_col in work.columns:
                work[int_col] = work[int_col].astype(int)

        # Validate Leak_Status matches Leak_Section consistency
        location_col = self.cols_cfg["targets"]["location"]
        leak_col = self.cols_cfg["targets"]["leak_status"]
        no_leak = self.config["labels"]["no_leak_label"]
        if location_col in work.columns and leak_col in work.columns:
            mismatch = (
                ((work[leak_col] == 1) & (work[location_col] == no_leak))
                | ((work[leak_col] == 0) & (work[location_col] != no_leak))
            )
            report["leak_label_mismatches"] = int(mismatch.sum())

        # Chronological sorting within each Run_ID
        if run_col in work.columns and ts_col in work.columns:
            work = work.sort_values([run_col, ts_col]).reset_index(drop=True)
        elif ts_col in work.columns:
            work = work.sort_values(ts_col).reset_index(drop=True)

        report["final_rows"] = int(len(work))
        report["missing_after"] = {c: int(v) for c, v in work.isna().sum().items() if v > 0}
        self.logger.info(
            "Preprocessing complete | rows=%d | duplicates_removed=%d | range_violations=%s",
            len(work),
            dup_count,
            report["sensor_range_violations"],
        )
        return work, report

    def generate_dataset_summary(
        self,
        df: pd.DataFrame,
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Compute descriptive statistics for numeric columns and save to CSV."""
        numeric_df = df.select_dtypes(include=[np.number])
        summary = numeric_df.describe().T
        summary["missing_count"] = df[numeric_df.columns].isna().sum()
        summary["unique_count"] = df[numeric_df.columns].nunique()
        summary = summary.round(6)
        summary.index.name = "column"

        if output_path is not None:
            target = resolve_path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            summary.to_csv(target)
            self.logger.info("Saved dataset summary to %s", target)
        return summary

    def split_by_run(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train/val/test sets using complete Run_ID groups.

        Stratifies runs jointly by Fault_Type and Risk_Level when every stratum
        has sufficient runs.
        """
        group_col = self.split_cfg["group_column"]
        strat_cols = self.split_cfg["stratify_columns"]
        train_size = float(self.split_cfg["train_size"])
        val_size = float(self.split_cfg["val_size"])
        test_size = float(self.split_cfg["test_size"])
        random_state = int(self.split_cfg["random_state"])

        if not np.isclose(train_size + val_size + test_size, 1.0):
            raise ValueError("train_size + val_size + test_size must equal 1.0")

        run_table = (
            df.groupby(group_col, sort=True)[strat_cols]
            .agg(lambda s: s.mode().iloc[0])
            .reset_index()
        )
        run_table["_strat_key"] = run_table[strat_cols].astype(str).agg(" | ".join, axis=1)

        # Verify joint stratification feasibility, else fall back to primary fault column
        min_count = int(run_table["_strat_key"].value_counts().min())
        if min_count >= 3:
            strat_target = run_table["_strat_key"]
        else:
            primary = strat_cols[0]
            if int(run_table[primary].value_counts().min()) >= 3:
                strat_target = run_table[primary]
                self.logger.warning(
                    "Falling back to '%s' stratification (min joint count=%d)",
                    primary,
                    min_count,
                )
            else:
                strat_target = None
                self.logger.warning("Disabling stratification due to sparse run counts")

        train_runs, temp_runs = train_test_split(
            run_table,
            train_size=train_size,
            random_state=random_state,
            stratify=strat_target,
        )

        # Split remaining temp_runs into val and test
        temp_strat = None
        if strat_target is not None:
            key_name = "_strat_key" if min_count >= 3 else strat_cols[0]
            if int(temp_runs[key_name].value_counts().min()) >= 2:
                temp_strat = temp_runs[key_name]

        relative_val_size = val_size / (val_size + test_size)
        val_runs, test_runs = train_test_split(
            temp_runs,
            train_size=relative_val_size,
            random_state=random_state,
            stratify=temp_strat,
        )

        train_ids = set(train_runs[group_col])
        val_ids = set(val_runs[group_col])
        test_ids = set(test_runs[group_col])

        # Strict zero-overlap guard
        assert train_ids.isdisjoint(val_ids), "Train and Val Run_IDs overlap!"
        assert train_ids.isdisjoint(test_ids), "Train and Test Run_IDs overlap!"
        assert val_ids.isdisjoint(test_ids), "Val and Test Run_IDs overlap!"

        ts_col = self.cols_cfg["timestamp"]
        sort_cols = [group_col, ts_col] if ts_col in df.columns else [group_col]

        train_df = df[df[group_col].isin(train_ids)].sort_values(sort_cols).reset_index(drop=True)
        val_df = df[df[group_col].isin(val_ids)].sort_values(sort_cols).reset_index(drop=True)
        test_df = df[df[group_col].isin(test_ids)].sort_values(sort_cols).reset_index(drop=True)

        self.logger.info(
            "Group split complete | train=%d rows (%d runs) | val=%d rows (%d runs) | test=%d rows (%d runs)",
            len(train_df),
            len(train_ids),
            len(val_df),
            len(val_ids),
            len(test_df),
            len(test_ids),
        )
        return train_df, val_df, test_df
