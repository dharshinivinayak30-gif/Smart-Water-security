"""Automated tests for dataset loading, preprocessing, and feature engineering."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import WaterDataLoader
from src.feature_engineering import FeatureEngineer
from src.preprocessing import WaterPreprocessor
from src.utils import load_config


@pytest.fixture()
def config() -> dict:
    return load_config(PROJECT_ROOT / "config" / "config.yaml")


@pytest.fixture()
def raw_df(config: dict) -> pd.DataFrame:
    loader = WaterDataLoader(config)
    return loader.load_csv()


def test_dataset_loading_and_none_preserved(config: dict, raw_df: pd.DataFrame) -> None:
    assert raw_df.shape == (1000, 18)
    assert "None" in set(raw_df["Leak_Section"])
    assert int((raw_df["Leak_Section"] == "None").sum()) == 600
    assert int(raw_df["Leak_Section"].isna().sum()) == 0
    assert int(raw_df["Run_ID"].nunique()) == 100


def test_missing_value_handling(config: dict, raw_df: pd.DataFrame) -> None:
    df_missing = raw_df.copy()
    df_missing.loc[0, "Flow_Rate_L_min"] = np.nan
    df_missing.loc[1, "Pressure_bar"] = np.nan
    df_missing.loc[2, "Tank_Low_Switch"] = np.nan
    df_missing.loc[10, "Leak_Section"] = np.nan

    preprocessor = WaterPreprocessor(config)
    cleaned, report = preprocessor.preprocess(df_missing)

    assert int(cleaned["Flow_Rate_L_min"].isna().sum()) == 0
    assert int(cleaned["Pressure_bar"].isna().sum()) == 0
    assert int(cleaned["Tank_Low_Switch"].isna().sum()) == 0
    assert cleaned.loc[cleaned["Run_ID"] == "RUN002", "Leak_Section"].iloc[0] == "None"
    assert len(report["missing_before"]) >= 3


def test_rolling_window_calculations_and_run_isolation(config: dict) -> None:
    sample = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2024-01-01", periods=8, freq="5s"),
            "Run_ID": ["R1", "R1", "R1", "R1", "R1", "R1", "R2", "R2"],
            "Flow_Rate_L_min": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 7.0, 9.0],
            "Pressure_bar": [1.0, 1.2, 1.1, 1.3, 1.5, 2.0, 0.5, 0.8],
            "Vibration_g": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.2, 0.4],
            "Tank_Low_Switch": [0, 0, 0, 0, 0, 0, 1, 1],
        }
    )
    fe = FeatureEngineer(config)
    out = fe.transform_batch(sample)

    # First row of R1
    assert np.isclose(out.loc[0, "Flow_Rolling_Mean_L_min"], 1.0)
    assert np.isclose(out.loc[0, "Vibration_Rolling_Std_g"], 0.0)
    assert np.isclose(out.loc[0, "Pressure_Change_bar"], 0.0)

    # 6th row of R1 uses rolling window of last 5: [2, 3, 4, 5, 10] -> mean 4.8
    assert np.isclose(out.loc[5, "Flow_Rolling_Mean_L_min"], 4.8)
    assert np.isclose(out.loc[5, "Vibration_Rolling_Std_g"], np.std([0.2, 0.3, 0.4, 0.5, 0.6], ddof=0))
    assert np.isclose(out.loc[5, "Pressure_Change_bar"], 0.5)

    # First row of R2 must reset rolling window and pressure change
    assert np.isclose(out.loc[6, "Flow_Rolling_Mean_L_min"], 7.0)
    assert np.isclose(out.loc[6, "Vibration_Rolling_Std_g"], 0.0)
    assert np.isclose(out.loc[6, "Pressure_Change_bar"], 0.0)


def test_feature_engineering_matches_dataset_columns(config: dict, raw_df: pd.DataFrame) -> None:
    preprocessor = WaterPreprocessor(config)
    clean_df, _ = preprocessor.preprocess(raw_df)
    fe = FeatureEngineer(config)
    computed = fe.transform_batch(clean_df)

    assert np.max(np.abs(computed["Flow_Rolling_Mean_L_min"] - clean_df["Flow_Rolling_Mean_L_min"])) <= 0.01
    assert np.max(np.abs(computed["Pressure_Rolling_Mean_bar"] - clean_df["Pressure_Rolling_Mean_bar"])) <= 0.002
    assert np.max(np.abs(computed["Vibration_Rolling_Std_g"] - clean_df["Vibration_Rolling_Std_g"])) <= 0.002
    assert np.max(np.abs(computed["Pressure_Change_bar"] - clean_df["Pressure_Change_bar"])) <= 1e-6


def test_data_leakage_prevention_and_run_split(config: dict, raw_df: pd.DataFrame) -> None:
    preprocessor = WaterPreprocessor(config)
    clean_df, _ = preprocessor.preprocess(raw_df)
    fe = FeatureEngineer(config)
    processed = fe.transform_batch(clean_df)

    X = fe.extract_feature_matrix(processed)
    excluded = set(config["columns"]["excluded_columns"])
    assert excluded.isdisjoint(set(X.columns))
    assert len(X.columns) == 8

    # Guard must raise if an excluded column is injected into feature config
    bad_cfg = copy.deepcopy(config)
    bad_cfg["columns"]["model_features"].append("Fault_Type")
    with pytest.raises(ValueError, match="Data leakage detected"):
        FeatureEngineer(bad_cfg)

    train_df, val_df, test_df = preprocessor.split_by_run(processed)
    train_runs = set(train_df["Run_ID"])
    val_runs = set(val_df["Run_ID"])
    test_runs = set(test_df["Run_ID"])
    assert len(train_runs) == 60
    assert len(val_runs) == 20
    assert len(test_runs) == 20
    assert train_runs.isdisjoint(val_runs)
    assert train_runs.isdisjoint(test_runs)
    assert val_runs.isdisjoint(test_runs)
