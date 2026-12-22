"""Automated tests for SmartWaterPredictor real-time inference engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import SmartWaterPredictor
from src.utils import load_config


@pytest.fixture()
def predictor() -> SmartWaterPredictor:
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    return SmartWaterPredictor(config=cfg, auto_load=True)


def test_normal_prediction(predictor: SmartWaterPredictor) -> None:
    predictor.reset_buffer()
    reading = {
        "Flow_Rate_L_min": 6.1,
        "Pressure_bar": 1.06,
        "Vibration_g": 0.035,
        "Tank_Low_Switch": 0,
    }
    res = predictor.predict(reading)
    assert isinstance(res, dict)
    assert res["fault_type"] == "Normal"
    assert res["anomaly_status"] == 0
    assert res["leak_status"] == 0
    assert res["risk_level"] == "Normal"
    assert res["leak_section"] == "None"
    assert res["system_status"] == "Normal"
    assert 0.0 <= res["fault_confidence"] <= 1.0
    assert 0.0 <= res["risk_confidence"] <= 1.0


def test_abnormal_burst_prediction(predictor: SmartWaterPredictor) -> None:
    predictor.reset_buffer()
    reading = {
        "Flow_Rate_L_min": 8.95,
        "Pressure_bar": 0.52,
        "Vibration_g": 0.36,
        "Tank_Low_Switch": 0,
    }
    res = predictor.predict(reading)
    assert isinstance(res, dict)
    assert res["fault_type"] == "Burst"
    assert res["anomaly_status"] == 1
    assert res["leak_status"] == 1
    assert res["risk_level"] == "High"
    assert res["leak_section"] in {"Section A", "Section B", "Section C"}
    assert res["system_status"] == "Critical"


@pytest.mark.parametrize(
    "bad_input",
    [
        {"Flow_Rate_L_min": 6.0, "Pressure_bar": 1.0},  # Missing fields
        {"Flow_Rate_L_min": -1.0, "Pressure_bar": 1.0, "Vibration_g": 0.05, "Tank_Low_Switch": 0},
        {"Flow_Rate_L_min": 6.0, "Pressure_bar": 1.0, "Vibration_g": 0.05, "Tank_Low_Switch": 2},
        {"Flow_Rate_L_min": "abc", "Pressure_bar": 1.0, "Vibration_g": 0.05, "Tank_Low_Switch": 0},
        '{"not_json": ',
    ],
)
def test_invalid_sensor_input(predictor: SmartWaterPredictor, bad_input: dict | str) -> None:
    with pytest.raises(ValueError):
        predictor.predict(bad_input)


def test_json_output_and_buffer_reset(predictor: SmartWaterPredictor) -> None:
    predictor.reset_buffer()
    assert len(predictor.buffer) == 0

    payload = {
        "Flow_Rate_L_min": 2.3,
        "Pressure_bar": 0.36,
        "Vibration_g": 0.12,
        "Tank_Low_Switch": 1,
    }
    raw_json = predictor.predict(payload, as_json=True)
    assert isinstance(raw_json, str)
    parsed = json.loads(raw_json)
    expected_keys = {
        "system_status",
        "anomaly_status",
        "fault_type",
        "leak_status",
        "risk_level",
        "leak_section",
        "fault_confidence",
        "risk_confidence",
        "maintenance_action",
    }
    assert expected_keys.issubset(parsed.keys())
    assert parsed["fault_type"] == "Low Tank"
    assert parsed["leak_status"] == 0
    assert parsed["leak_section"] == "None"
    assert len(predictor.buffer) == 1

    # Exceed maxlen=5 to confirm cap
    for _ in range(7):
        predictor.predict(payload)
    assert len(predictor.buffer) == 5

    predictor.reset_buffer()
    assert len(predictor.buffer) == 0


def test_prediction_consistency_after_model_reload() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    p1 = SmartWaterPredictor(config=cfg, auto_load=True)
    p2 = SmartWaterPredictor(config=cfg, auto_load=True)

    readings = [
        {"Timestamp": "2024-01-01 00:00:00", "Flow_Rate_L_min": 7.1, "Pressure_bar": 0.85, "Vibration_g": 0.11, "Tank_Low_Switch": 0},
        {"Timestamp": "2024-01-01 00:00:05", "Flow_Rate_L_min": 7.3, "Pressure_bar": 0.82, "Vibration_g": 0.13, "Tank_Low_Switch": 0},
    ]
    for r in readings:
        out1 = p1.predict(r)
        out2 = p2.predict(r)
        assert out1 == out2
