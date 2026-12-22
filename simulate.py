"""ESP32 real-time sensor stream simulator replaying held-out experimental runs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data_loader import WaterDataLoader
from src.feature_engineering import FeatureEngineer
from src.predictor import SmartWaterPredictor
from src.preprocessing import WaterPreprocessor
from src.utils import load_config, resolve_path, setup_logging

SCENARIO_OPTIONS = {
    "1": "Normal",
    "2": "Small Leak",
    "3": "Burst",
    "4": "Blockage",
    "5": "Low Tank",
}


def load_held_out_test_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load held-out test runs (strictly unseen during model training)."""
    test_path = resolve_path(config["paths"]["test_data"])
    if test_path.exists():
        df = pd.read_csv(test_path, keep_default_na=False)
        df[config["columns"]["targets"]["location"]] = df[
            config["columns"]["targets"]["location"]
        ].astype(str)
        df[config["columns"]["timestamp"]] = pd.to_datetime(
            df[config["columns"]["timestamp"]], errors="coerce"
        )
        return df

    loader = WaterDataLoader(config)
    preprocessor = WaterPreprocessor(config)
    fe = FeatureEngineer(config)
    raw = loader.load_csv()
    clean, _ = preprocessor.preprocess(raw)
    processed = fe.transform_batch(clean)
    _, _, test_df = preprocessor.split_by_run(processed)
    return test_df


def run_simulation(
    scenario: str,
    interval_seconds: float = 5.0,
    speed: float = 1.0,
    max_runs: int = 1,
    predictor: SmartWaterPredictor | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay held-out sensor readings for a chosen scenario in chronological order."""
    if speed <= 0:
        raise ValueError("Simulation speed multiplier must be > 0.")

    cfg = config if config is not None else load_config()
    engine = predictor if predictor is not None else SmartWaterPredictor(config=cfg)
    test_df = load_held_out_test_data(cfg)

    fault_col = cfg["columns"]["targets"]["fault"]
    run_col = cfg["columns"]["run_id"]
    ts_col = cfg["columns"]["timestamp"]
    raw_cols = cfg["columns"]["raw_features"]

    matching = test_df[test_df[fault_col] == scenario]
    if matching.empty:
        raise ValueError(f"No held-out test runs found for scenario: {scenario!r}")

    run_ids = sorted(matching[run_col].unique())[:max_runs]
    sleep_time = max(0.0, interval_seconds / speed)

    print("\n" + "=" * 118)
    print(
        f"ESP32 SENSOR SIMULATION | Scenario: {scenario} | Runs: {run_ids} | "
        f"Interval: {interval_seconds:.2f}s | Speed: {speed:.2f}x (effective {sleep_time:.2f}s)"
    )
    print("=" * 118)
    header = (
        f"{'Timestamp':<19} | {'Flow':>5} | {'Pres':>5} | {'Vib':>5} | {'Tank':>4} | "
        f"{'Pred Fault':<10} | {'Risk':<6} | {'Section':<9} | {'Actual':<10} | {'Match'}"
    )
    print(header)
    print("-" * 118)

    total = 0
    correct = 0
    records: list[dict[str, Any]] = []

    for run_id in run_ids:
        # Reset rolling buffer between experimental runs
        engine.reset_buffer()
        run_df = matching[matching[run_col] == run_id].sort_values(ts_col)

        for _, row in run_df.iterrows():
            # Strictly keep actual labels separate from prediction inputs
            sensor_payload = {
                "Timestamp": str(row[ts_col]),
                "Flow_Rate_L_min": float(row["Flow_Rate_L_min"]),
                "Pressure_bar": float(row["Pressure_bar"]),
                "Vibration_g": float(row["Vibration_g"]),
                "Tank_Low_Switch": int(row["Tank_Low_Switch"]),
            }
            actual_fault = str(row[fault_col])
            pred = engine.predict(sensor_payload)
            assert isinstance(pred, dict)

            is_correct = pred["fault_type"] == actual_fault
            total += 1
            correct += int(is_correct)
            tank_str = "LOW" if sensor_payload["Tank_Low_Switch"] == 1 else "OK"

            print(
                f"{str(row[ts_col])[:19]:<19} | "
                f"{sensor_payload['Flow_Rate_L_min']:>5.2f} | "
                f"{sensor_payload['Pressure_bar']:>5.3f} | "
                f"{sensor_payload['Vibration_g']:>5.3f} | "
                f"{tank_str:>4} | "
                f"{pred['fault_type']:<10} | "
                f"{pred['risk_level']:<6} | "
                f"{pred['leak_section']:<9} | "
                f"{actual_fault:<10} | "
                f"{'YES' if is_correct else 'NO'}"
            )
            records.append(
                {
                    "run_id": run_id,
                    "input": {c: sensor_payload[c] for c in raw_cols},
                    "actual_fault": actual_fault,
                    "prediction": pred,
                    "correct": is_correct,
                }
            )

            if sleep_time > 0:
                time.sleep(sleep_time)

    accuracy = correct / total if total > 0 else 0.0
    print("-" * 118)
    print(f"Simulation finished | Correct: {correct}/{total} ({accuracy * 100:.2f}%)")
    print("=" * 118 + "\n")
    return {"scenario": scenario, "total": total, "correct": correct, "accuracy": accuracy, "records": records}


def prompt_interactive_simulation(predictor: SmartWaterPredictor | None = None) -> None:
    """Interactive menu for selecting a simulation scenario and speed."""
    cfg = load_config()
    print("\nSelect ESP32 Simulation Scenario:")
    for key, label in SCENARIO_OPTIONS.items():
        print(f"  {key}. {label}")
    choice = input("Choice (1-5) [default 1]: ").strip() or "1"
    scenario = SCENARIO_OPTIONS.get(choice)
    if scenario is None:
        print("Invalid scenario choice.")
        return

    default_interval = float(cfg["simulation"]["default_interval_seconds"])
    speed_raw = input(f"Simulation speed multiplier (e.g. 1=5s, 5=1s, 10=0.5s) [default 5]: ").strip()
    try:
        speed = float(speed_raw) if speed_raw else 5.0
    except ValueError:
        print("Invalid speed value; using 5.0x.")
        speed = 5.0

    try:
        run_simulation(
            scenario=scenario,
            interval_seconds=default_interval,
            speed=speed,
            max_runs=1,
            predictor=predictor,
            config=cfg,
        )
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate ESP32 sensor readings from held-out runs.")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_OPTIONS.values()),
        default=None,
        help="Scenario to simulate (if omitted, opens interactive prompt).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Base interval in seconds between readings (default from config: 5.0).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speed multiplier (e.g., 5 = 5x faster, 100 = nearly instant).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of held-out runs to replay.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    logger = setup_logging(log_file=cfg["logging"]["log_file"], level=cfg["logging"]["level"])
    predictor = SmartWaterPredictor(config=cfg, logger=logger)

    if args.scenario is None:
        prompt_interactive_simulation(predictor=predictor)
    else:
        interval = (
            args.interval
            if args.interval is not None
            else float(cfg["simulation"]["default_interval_seconds"])
        )
        run_simulation(
            scenario=args.scenario,
            interval_seconds=interval,
            speed=args.speed,
            max_runs=max(1, args.runs),
            predictor=predictor,
            config=cfg,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
