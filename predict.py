"""Interactive and JSON-capable prediction CLI for Smart Water ML."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulate import prompt_interactive_simulation
from src.predictor import SmartWaterPredictor
from src.utils import load_config, load_json, resolve_path, setup_logging


def print_prediction(result: dict[str, Any]) -> None:
    """Render a prediction result dict in a clean terminal layout."""
    print("\n" + "-" * 58)
    print("PREDICTION RESULT")
    print("-" * 58)
    print(f"Timestamp          : {result['timestamp']}")
    print(f"System Status      : {result['system_status']}")
    print(f"Anomaly Status     : {result['anomaly_status']} ({'Abnormal' if result['anomaly_status'] == 1 else 'Normal'})")
    print(f"Fault Type         : {result['fault_type']} (confidence: {result['fault_confidence']:.2%})")
    print(f"Leak Status        : {result['leak_status']} ({'Leak Detected' if result['leak_status'] == 1 else 'No Leak'})")
    print(f"Risk Level         : {result['risk_level']} (confidence: {result['risk_confidence']:.2%})")
    print(f"Leak Section       : {result['leak_section']}")
    print(f"Rolling Buffer Size: {result['buffer_size']}")
    print(f"Maintenance Action : {result['maintenance_action']}")
    print("-" * 58)


def handle_manual_input(predictor: SmartWaterPredictor, as_json: bool = False) -> None:
    """Collect manual sensor readings from terminal and predict."""
    try:
        flow = float(input("Enter Flow Rate (L/min): ").strip())
        pressure = float(input("Enter Pressure (bar): ").strip())
        vibration = float(input("Enter Vibration (g): ").strip())
        tank_switch = int(input("Enter Tank Low Switch (0/1): ").strip())
    except ValueError:
        print("Error: Please enter valid numeric sensor readings.")
        return

    payload = {
        "Flow_Rate_L_min": flow,
        "Pressure_bar": pressure,
        "Vibration_g": vibration,
        "Tank_Low_Switch": tank_switch,
    }
    try:
        result = predictor.predict(payload, as_json=as_json)
    except ValueError as exc:
        print(f"Validation error: {exc}")
        return

    if as_json:
        print(result)
    else:
        assert isinstance(result, dict)
        print_prediction(result)


def handle_view_performance(config: dict[str, Any]) -> None:
    """Display saved model evaluation metrics from reports/metrics.json."""
    metrics_path = resolve_path(config["paths"]["metrics_file"])
    if not metrics_path.exists():
        print("No evaluation metrics found. Run 'python train.py' first.")
        return

    metrics = load_json(metrics_path)
    print("\n" + "=" * 72)
    print("SAVED MODEL PERFORMANCE SUMMARY (TEST SET)")
    print("=" * 72)
    for model_name, data in metrics.get("models", {}).items():
        tm = data.get("test", {})
        print(
            f"{model_name:<20} | Acc: {tm.get('accuracy', 0):.4f} | "
            f"Prec: {tm.get('precision', 0):.4f} | Rec: {tm.get('recall', 0):.4f} | "
            f"MacroF1: {tm.get('macro_f1', 0):.4f} | n={tm.get('samples', 0)}"
        )
    print("=" * 72)


def interactive_loop(predictor: SmartWaterPredictor) -> None:
    """Main interactive terminal menu loop."""
    while True:
        print("\nSMART WATER INFRASTRUCTURE MANAGEMENT SYSTEM\n")
        print("1. Manual Sensor Input")
        print("2. Live Sensor Simulation")
        print("3. View Model Performance")
        print("4. Reset Sensor History")
        print("5. Exit")

        choice = input("\nSelect an option (1-5): ").strip()
        if choice == "1":
            handle_manual_input(predictor, as_json=False)
        elif choice == "2":
            prompt_interactive_simulation(predictor=predictor)
        elif choice == "3":
            handle_view_performance(predictor.config)
        elif choice == "4":
            predictor.reset_buffer()
            print("Sensor history buffer has been reset.")
        elif choice == "5":
            print("Exiting Smart Water Infrastructure Management System.")
            break
        else:
            print("Invalid option. Please choose a number between 1 and 5.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Water Infrastructure ML prediction CLI."
    )
    parser.add_argument(
        "--json-input",
        type=str,
        default=None,
        help="Single JSON string of sensor readings for headless backend integration.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Print prediction output as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    logger = setup_logging(
        log_file=config["logging"]["log_file"],
        level=config["logging"]["level"],
    )
    predictor = SmartWaterPredictor(config=config, logger=logger)

    if args.json_input is not None:
        result = predictor.predict(args.json_input, as_json=True)
        print(result)
        return 0

    try:
        interactive_loop(predictor)
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
