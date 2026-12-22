"""Automated tests for model training, saving, and loading."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detector import AnomalyDetector
from src.data_loader import WaterDataLoader
from src.fault_classifier import FaultClassifier
from src.feature_engineering import FeatureEngineer
from src.leak_localizer import LeakLocalizer
from src.preprocessing import WaterPreprocessor
from src.risk_classifier import RiskClassifier
from src.utils import load_config


@pytest.fixture()
def fast_config() -> dict:
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config" / "config.yaml"))
    for key in ["fault_classifier", "risk_classifier", "leak_localizer"]:
        cfg["models"][key]["base_params"]["n_estimators"] = 20
        cfg["models"][key]["tuning"]["enabled"] = False
    cfg["models"]["anomaly_detector"]["params"]["n_estimators"] = 30
    return cfg


def test_model_training_saving_and_loading(fast_config: dict, tmp_path: Path) -> None:
    loader = WaterDataLoader(fast_config)
    preprocessor = WaterPreprocessor(fast_config)
    fe = FeatureEngineer(fast_config)

    raw_df = loader.load_csv()
    clean_df, _ = preprocessor.preprocess(raw_df)
    processed = fe.transform_batch(clean_df)
    train_df, val_df, test_df = preprocessor.split_by_run(processed)

    X_train = fe.extract_feature_matrix(train_df)
    X_val = fe.extract_feature_matrix(val_df)
    X_test = fe.extract_feature_matrix(test_df)

    # Anomaly detector
    anom = AnomalyDetector(fast_config)
    anom.fit(X_train, train_df["Anomaly_Status"], X_val, val_df["Anomaly_Status"])
    anom_path = anom.save(tmp_path / "anomaly_model.pkl")
    assert anom_path.exists()
    anom_loaded = AnomalyDetector.load(anom_path, fast_config)
    assert (anom.predict(X_test) == anom_loaded.predict(X_test)).all()

    # Fault classifier
    fault = FaultClassifier(fast_config)
    fault.fit(X_train, train_df["Fault_Type"], groups=train_df["Run_ID"])
    fault_path = fault.save(tmp_path / "fault_model.pkl")
    assert fault_path.exists()
    fault_loaded = FaultClassifier.load(fault_path, fast_config)
    assert (fault.predict(X_test) == fault_loaded.predict(X_test)).all()

    # Risk classifier
    risk = RiskClassifier(fast_config)
    risk.fit(X_train, train_df["Risk_Level"], groups=train_df["Run_ID"])
    risk_path = risk.save(tmp_path / "risk_model.pkl")
    assert risk_path.exists()
    risk_loaded = RiskClassifier.load(risk_path, fast_config)
    assert (risk.predict(X_test) == risk_loaded.predict(X_test)).all()

    # Leak localizer
    loc = LeakLocalizer(fast_config)
    loc.fit(X_train, train_df["Leak_Section"], train_df["Leak_Status"], groups=train_df["Run_ID"])
    loc_path = loc.save(tmp_path / "location_model.pkl")
    assert loc_path.exists()
    loc_loaded = LeakLocalizer.load(loc_path, fast_config)
    leak_test = X_test.loc[test_df["Leak_Status"] == 1]
    assert (loc.predict(leak_test) == loc_loaded.predict(leak_test)).all()
    assert loc_loaded.predict_if_leak(X_test.iloc[[0]], leak_status=0) == ("None", None)
