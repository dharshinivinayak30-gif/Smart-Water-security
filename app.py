"""FastAPI web dashboard backend for Smart Water Infrastructure Management System."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from simulate import load_held_out_test_data
from src.predictor import SmartWaterPredictor
from src.utils import load_config, load_json, resolve_path, setup_logging

config = load_config()
logger = setup_logging(
    log_file=config["logging"]["log_file"],
    level=config["logging"]["level"],
)
predictor = SmartWaterPredictor(config=config, logger=logger)
prediction_history: list[dict[str, Any]] = []

app = FastAPI(
    title="Smart Water Infrastructure Management System",
    version="1.0.0",
    description="Web interface and JSON API for real-time Smart Water ML predictions.",
)

figures_dir = resolve_path(config["paths"]["figures_dir"])
if figures_dir.exists():
    app.mount("/figures", StaticFiles(directory=str(figures_dir)), name="figures")

web_dir = PROJECT_ROOT / "web"
web_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")


class SensorInput(BaseModel):
    Flow_Rate_L_min: float = Field(..., description="Flow rate in L/min")
    Pressure_bar: float = Field(..., description="Pressure in bar")
    Vibration_g: float = Field(..., description="Vibration in g")
    Tank_Low_Switch: int = Field(..., description="Float switch status (0 or 1)")
    Timestamp: str | None = Field(default=None, description="Optional ISO timestamp")


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page web dashboard."""
    index_path = web_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service health and current rolling buffer size."""
    return {
        "status": "ok",
        "models_loaded": predictor.models_loaded,
        "buffer_size": len(predictor.buffer),
        "window_size": predictor.window_size,
    }


@app.post("/api/predict")
def predict_endpoint(payload: SensorInput) -> dict[str, Any]:
    """Run real-time ML prediction on one sensor reading."""
    data = payload.model_dump()
    if data.get("Timestamp") is None:
        data.pop("Timestamp", None)
    try:
        result = predictor.predict(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    assert isinstance(result, dict)
    entry = {
        **result,
        "input": {
            "Flow_Rate_L_min": payload.Flow_Rate_L_min,
            "Pressure_bar": payload.Pressure_bar,
            "Vibration_g": payload.Vibration_g,
            "Tank_Low_Switch": payload.Tank_Low_Switch,
        },
    }
    prediction_history.insert(0, entry)
    if len(prediction_history) > 50:
        prediction_history.pop()
    return entry


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    """Return recent predictions made in the current session."""
    return {
        "buffer_size": len(predictor.buffer),
        "window_size": predictor.window_size,
        "history": prediction_history,
    }


@app.post("/api/reset")
def reset_buffer() -> dict[str, Any]:
    """Clear the 5-reading rolling sensor buffer and session history."""
    predictor.reset_buffer()
    prediction_history.clear()
    return {"status": "reset", "buffer_size": 0}


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    """Return saved model evaluation metrics and available figure filenames."""
    metrics_path = resolve_path(config["paths"]["metrics_file"])
    metadata_path = resolve_path(config["paths"]["metadata_file"])

    metrics = load_json(metrics_path) if metrics_path.exists() else {}
    metadata = load_json(metadata_path) if metadata_path.exists() else {}
    figures = (
        sorted(p.name for p in figures_dir.glob("*.png"))
        if figures_dir.exists()
        else []
    )
    return {
        "metrics": metrics,
        "metadata": {
            "training_date_utc": metadata.get("training_date_utc"),
            "dataset_split": metadata.get("dataset_split"),
            "anomaly_threshold": metadata.get("anomaly_threshold"),
            "rolling_window_size": metadata.get("rolling_window_size"),
        },
        "figures": figures,
    }


@app.get("/api/simulate/{scenario}")
def get_simulation_run(scenario: str) -> dict[str, Any]:
    """Return one held-out test run for the requested scenario (labels kept separate)."""
    valid_scenarios = {"Normal", "Small Leak", "Burst", "Blockage", "Low Tank"}
    if scenario not in valid_scenarios:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid scenario '{scenario}'. Choose one of {sorted(valid_scenarios)}.",
        )

    test_df = load_held_out_test_data(config)
    fault_col = config["columns"]["targets"]["fault"]
    run_col = config["columns"]["run_id"]
    ts_col = config["columns"]["timestamp"]

    subset = test_df[test_df[fault_col] == scenario]
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"No test runs found for '{scenario}'.")

    run_id = sorted(subset[run_col].unique())[0]
    run_df = subset[subset[run_col] == run_id].sort_values(ts_col)

    readings = []
    for _, row in run_df.iterrows():
        readings.append(
            {
                "Timestamp": str(row[ts_col]),
                "Flow_Rate_L_min": float(row["Flow_Rate_L_min"]),
                "Pressure_bar": float(row["Pressure_bar"]),
                "Vibration_g": float(row["Vibration_g"]),
                "Tank_Low_Switch": int(row["Tank_Low_Switch"]),
                "actual_fault": str(row[fault_col]),
                "actual_risk": str(row["Risk_Level"]),
                "actual_section": str(row["Leak_Section"]),
            }
        )
    return {"scenario": scenario, "run_id": run_id, "readings": readings}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
