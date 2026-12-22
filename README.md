# Smart Water Infrastructure Management System — AI/ML Module

An independent, modular, configuration-driven Machine Learning module for real-time water pipeline monitoring, anomaly detection, fault classification, risk estimation, probable leak localization, and advisory maintenance recommendations.

---

## Abstract

Water distribution pipelines frequently suffer undetected small leaks, sudden pipe bursts, blockages, and tank depletion events that waste water, damage infrastructure, and interrupt service. This project implements a trainable Python ML module designed to ingest four IoT sensor readings from an ESP32 microcontroller (flow rate, pressure, vibration, and tank-level float switch), compute rolling temporal features with a leak-free shared pipeline, and run four specialized Machine Learning models to detect abnormal behavior, classify pipeline faults, predict risk severity, localize probable leak sections, and produce rule-based maintenance recommendations.

---

## Problem Statement

Traditional threshold-based water monitoring produces false alarms during normal fluctuations and fails to distinguish between different failure modes (such as a blockage vs. a low storage tank or a small leak vs. a burst). Furthermore, real-time monitoring systems require:
- Consistent feature computation between offline model training and live streaming inference
- Zero data leakage across experimental runs during evaluation
- Explainable risk and advisory maintenance guidance separated from ML classification
- Lightweight, headless inference suitable for future ESP32 + FastAPI + database integration

---

## Project Objectives

1. Perform **real-time anomaly detection** using an unsupervised Isolation Forest trained solely on normal operating readings.
2. Perform **pipeline fault classification** across five states: `Normal`, `Small Leak`, `Burst`, `Blockage`, and `Low Tank`.
3. Derive binary **leak detection (`Leak_Status`)** deterministically from predicted `Fault_Type`.
4. Perform **risk level prediction** across four severity classes: `Normal`, `Low`, `Medium`, and `High`.
5. Predict **probable leak location** (`Section A`, `Section B`, `Section C`) conditionally only when a leak is detected (returning `"None"` otherwise).
6. Provide **rule-based maintenance recommendations** (advisory only; no automatic control of physical pumps or valves).
7. Deliver a production-structured codebase with CLI tools, ESP32 sensor simulation, Jupyter notebooks, evaluation reports, visualizations, and automated Pytest verification.

---

## System & ML Architecture

```mermaid
flowchart LR
    subgraph Sensors["IoT Sensor Layer (Future ESP32)"]
        S1["YF-S201 Flow Sensor<br/>(L/min)"]
        S2["Pressure Transducer<br/>(bar)"]
        S3["MPU6050 Vibration<br/>(g)"]
        S4["Float Switch<br/>(Tank_Low_Switch 0/1)"]
    end

    subgraph Engine["SmartWaterPredictor (Real-Time Engine)"]
        V["Input Validator"]
        B["Rolling Buffer<br/>(Window = 5 Readings)"]
        FE["Shared Feature Engineering<br/>(8 Features)"]
    end

    subgraph Models["Trained ML Models (.pkl)"]
        M1["Model 1: Isolation Forest<br/>Anomaly_Status (0/1)"]
        M2["Model 2: Random Forest<br/>Fault_Type (5 Classes)"]
        M3["Model 3: Random Forest<br/>Risk_Level (4 Classes)"]
        LD["Derived Logic<br/>Leak_Status (0/1)"]
        M4["Model 4: Random Forest<br/>Leak_Section (A/B/C)"]
    end

    subgraph Output["Advisory Output"]
        R["Rule-Based Maintenance<br/>Recommender"]
        JSON["Structured JSON / CLI Output"]
    end

    S1 & S2 & S3 & S4 --> V --> B --> FE
    FE --> M1
    FE --> M2 --> LD
    FE --> M3
    FE --> M4
    LD -->|"Only if Leak_Status = 1"| M4
    LD -->|"If Leak_Status = 0 → 'None'"| R
    M1 & M2 & M3 & M4 --> R --> JSON
```

---

## Dataset Explanation

- **Source file copied to**: `data/raw/smart_water_infrastructure_dataset.csv`
- **Original filename note**: On the local system the uploaded file in `Downloads` was named `smart_water_infrastructure_dataset.csv` (1000 rows × 18 columns). It was copied unmodified into `data/raw/` while keeping the original file untouched.
- **Data source**: All 1000 rows carry `Data_Source = Synthetic_Adapted`.
- **Structure**: 100 experimental runs (`RUN001`–`RUN100`), each with 10 consecutive readings sampled every 5 seconds.
- **Data quality**:
  - Missing values: `0`
  - Duplicate rows: `0`
  - Out-of-range sensor values: `0`
  - Literal `"None"` string in `Leak_Section` is preserved as the valid no-leak class (`keep_default_na=False`).
- **Class distributions**:
  - `Fault_Type`: `Normal` (200), `Small Leak` (200), `Burst` (200), `Blockage` (200), `Low Tank` (200)
  - `Risk_Level`: `High` (400), `Medium` (300), `Normal` (200), `Low` (100)
  - `Anomaly_Status`: `0` (200), `1` (800)
  - `Leak_Status`: `0` (600), `1` (400)
  - `Leak_Section`: `None` (600), `Section A` (170), `Section B` (110), `Section C` (120)

> **Important Note on Synthetic Data:** This dataset contains **synthetic readings** (`Synthetic_Adapted`). Although the pipeline and models are complete and tested end-to-end, **real-world ESP32 sensor validation and calibration** on physical pipeline hardware are required before field deployment.

---

## Feature Engineering

The exact same `FeatureEngineer` class (`src/feature_engineering.py`) is used during batch training and live streaming inference.

| Feature | Type | Calculation |
|---|---|---|
| `Flow_Rate_L_min` | Raw | Direct reading from YF-S201 sensor |
| `Pressure_bar` | Raw | Direct reading from pressure transducer |
| `Vibration_g` | Raw | Direct reading from MPU6050 sensor |
| `Tank_Low_Switch` | Raw | Binary float switch (`0` = OK, `1` = Low) |
| `Flow_Rolling_Mean_L_min` | Engineered | Rolling mean (`window=5, min_periods=1`) |
| `Pressure_Rolling_Mean_bar` | Engineered | Rolling mean (`window=5, min_periods=1`) |
| `Vibration_Rolling_Std_g` | Engineered | Rolling std (`window=5, min_periods=1, ddof=0`) |
| `Pressure_Change_bar` | Engineered | `current_pressure - previous_pressure` (`0.0` for first reading of a run) |

All rolling calculations are executed strictly **within each `Run_ID`** sorted chronologically by `Timestamp`. In real-time prediction, `SmartWaterPredictor` maintains a `deque(maxlen=5)` rolling buffer that resets between experimental runs or on demand.

**Excluded columns (data leakage prevention):** `Timestamp`, `Run_ID`, `Fault_Type`, `Risk_Level`, `Anomaly_Status`, `Leak_Status`, `Leak_Section`, `Source_Row_ID`, `Source_Sensor_ID`, and `Data_Source`. `FeatureEngineer` actively asserts that none of these columns appear in the model feature matrix.

---

## Algorithms & Leak Logic

| Model File | Algorithm | Training Subset | Tuning / Calibration | Target |
|---|---|---|---|---|
| `anomaly_model.pkl` | `IsolationForest` | Normal training rows (`Anomaly_Status == 0`, n=120) | Margin/max-F1 threshold tuned on validation set (`threshold=0.0985`) | `Anomaly_Status` (`0`/`1`) |
| `fault_model.pkl` | `RandomForestClassifier` | All training rows (n=600, 60 runs) | `RandomizedSearchCV` + `GroupKFold(4)` (`f1_macro`) | `Fault_Type` (5 classes) |
| `risk_model.pkl` | `RandomForestClassifier` | All training rows (n=600, 60 runs) | `RandomizedSearchCV` + `GroupKFold(4)` (`f1_macro`) | `Risk_Level` (4 classes) |
| `location_model.pkl` | `RandomForestClassifier` | Leak training rows only (`Leak_Status == 1`, n=240) | `RandomizedSearchCV` + `GroupKFold(4)` (`f1_macro`) | `Leak_Section` (`A`/`B`/`C`) |

**Deterministic leak status derivation (from predicted `Fault_Type`):**
- `Normal` → `0`
- `Small Leak` → `1`
- `Burst` → `1`
- `Blockage` → `0`
- `Low Tank` → `0`

---

## Splitting Strategy & Zero-Leakage Guarantee

The 100 experimental runs are split **strictly by complete `Run_ID` groups**, stratified jointly by `Fault_Type` and `Risk_Level` (`random_state=42`):
- **Training**: 60 runs (600 rows)
- **Validation**: 20 runs (200 rows)
- **Test (held-out)**: 20 runs (200 rows)

Readings from the same `Run_ID` never appear in more than one split.

---

## Actual Model Performance (Held-Out Test Set)

All metrics below were generated by running `python train.py` and `python evaluate.py` (saved in `reports/metrics.json` and `reports/classification_report.txt`).

| Model | Test Samples | Accuracy | Precision | Recall | Macro F1 | FPR | FNR | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Anomaly Detector** (`IsolationForest`) | 200 | **0.9950** | 1.0000 | 0.9938 | **0.9923** | 0.0000 | 0.0063 | 0.211 s |
| **Fault Classifier** (`RandomForest`) | 200 | **0.9500** | 0.9600 | 0.9500 | **0.9492** | 0.0125 | 0.0500 | 14.048 s |
| **Risk Classifier** (`RandomForest`) | 200 | **0.9500** | 0.9600 | 0.9500 | **0.8889** | 0.0156 | 0.1250 | 8.664 s |
| **Leak Localizer** (`RandomForest`, leak rows only) | 80 | **0.7750** | 0.7782 | 0.7750 | **0.7226** | 0.1306 | 0.2833 | 7.990 s |
| *Derived Leak Status (from Fault_Type)* | 200 | **0.9500** | 1.0000 | 0.8750 | *F1: 0.9333* | 0.0000 | 0.1250 | — |

**Key Generalization Observation:** Because strict `Run_ID` group splitting prevents leakage across splits, the test set reveals an honest edge case: **`RUN058`** (a `Low`-risk `Small Leak` run) has an unusually high rolling mean pressure (`0.989 bar` vs. `0.812–0.850 bar` across training `Low`-risk small leaks), causing all 10 readings of `RUN058` to be misclassified as `Normal`. All `Burst`, `Blockage`, and `Low Tank` test runs achieved `1.00` F1-score.

Generated visualizations in `reports/figures/`:
- `dataset_distribution.png`
- `correlation_heatmap.png`
- `fault_distribution.png`
- `risk_distribution.png`
- `anomaly_confusion_matrix.png`
- `fault_confusion_matrix.png`
- `risk_confusion_matrix.png`
- `leak_location_confusion_matrix.png`
- `feature_importance.png`
- `model_accuracy_comparison.png`
- `model_performance_comparison.png`

---

## Project Folder Structure

```text
SmartWaterML/
├── data/
│   ├── raw/                        # smart_water_infrastructure_dataset.csv
│   └── processed/                  # full_processed.csv, train.csv, val.csv, test.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # CSV loading & schema validation
│   ├── preprocessing.py            # Cleaning, validation & Run_ID group splitting
│   ├── feature_engineering.py      # Shared rolling feature pipeline
│   ├── anomaly_detector.py         # Isolation Forest wrapper & threshold calibration
│   ├── fault_classifier.py         # Random Forest fault classifier
│   ├── risk_classifier.py          # Random Forest risk classifier
│   ├── leak_localizer.py           # Leak-only Random Forest section localizer
│   ├── model_trainer.py            # End-to-end training & metadata pipeline
│   ├── model_evaluator.py          # Metrics, classification reports & figures
│   ├── predictor.py                # Stateful SmartWaterPredictor engine
│   ├── recommendations.py          # Rule-based advisory maintenance actions
│   └── utils.py                    # Config, logging, JSON/joblib helpers
├── models/
│   ├── anomaly_model.pkl
│   ├── fault_model.pkl
│   ├── risk_model.pkl
│   ├── location_model.pkl
│   └── model_metadata.json
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_model_testing.ipynb
├── reports/
│   ├── figures/                    # 11 PNG visualizations
│   ├── metrics.json
│   ├── classification_report.txt
│   └── dataset_summary.csv
├── config/
│   └── config.yaml
├── tests/
│   ├── test_preprocessing.py
│   ├── test_training.py
│   └── test_prediction.py
├── logs/
├── train.py
├── predict.py
├── evaluate.py
├── simulate.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation Instructions (Windows)

```powershell
cd SmartWaterML
python -m venv --system-site-packages .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> Environment verified with Python 3.13.15, pandas 3.0.5, NumPy 2.5.2, scikit-learn 1.9.0, matplotlib 3.11.1, seaborn 0.13.2, joblib 1.5.3, PyYAML 6.0.3, and pytest 9.2.0.

---

## Usage & Commands

Run all commands from the `SmartWaterML/` project root (with `.venv` activated):

```powershell
# 1. Train all four models, save artifacts, and generate evaluation reports/figures
python train.py

# 2. Re-evaluate saved models and regenerate reports
python evaluate.py

# 3. Launch interactive prediction terminal
python predict.py

# 4. Headless JSON prediction (for backend/API testing)
python predict.py --json-input "{\"Flow_Rate_L_min\": 8.95, \"Pressure_bar\": 0.52, \"Vibration_g\": 0.36, \"Tank_Low_Switch\": 0}"

# 5. Simulate ESP32 sensor stream from held-out experimental runs
python simulate.py
python simulate.py --scenario Burst --speed 5 --runs 1

# 6. Run automated test suite
python -m pytest -v
```

---

## Sample Input & Output

**Input:**
```json
{
  "Flow_Rate_L_min": 8.95,
  "Pressure_bar": 0.52,
  "Vibration_g": 0.36,
  "Tank_Low_Switch": 0
}
```

**Actual Output (generated by trained models):**
```json
{
  "timestamp": "2026-12-22 04:50:28",
  "system_status": "Critical",
  "anomaly_status": 1,
  "anomaly_score": 0.2013,
  "fault_type": "Burst",
  "leak_status": 1,
  "risk_level": "High",
  "leak_section": "Section B",
  "fault_confidence": 0.9974,
  "risk_confidence": 0.9971,
  "location_confidence": 0.9554,
  "maintenance_action": "Immediate inspection required near Section B. Verify burst severity on-site and alert maintenance team to consider manual isolation.",
  "buffer_size": 1,
  "engineered_features": {
    "Flow_Rolling_Mean_L_min": 8.95,
    "Pressure_Rolling_Mean_bar": 0.52,
    "Vibration_Rolling_Std_g": 0.0,
    "Pressure_Change_bar": 0.0
  }
}
```

---

## Retraining Procedure

1. Replace or append real, labeled sensor logs in `data/raw/` (preserving all 18 required columns and keeping `Leak_Section = "None"` for non-leak readings).
2. Update `config/config.yaml` if sensor bounds, class labels, or hyperparameter ranges change.
3. Run `python train.py` to regenerate processed splits, retrain all four models with `GroupKFold` `RandomizedSearchCV`, recalibrate the Isolation Forest validation threshold, overwrite `models/*.pkl` and `models/model_metadata.json`, and refresh all reports and figures.
4. Run `python -m pytest -v` to verify pipeline integrity before deploying updated artifacts.

---

## Future Integration Roadmap

1. **ESP32 Integration:** Stream JSON payloads over Wi-Fi/MQTT every 5 seconds from YF-S201 (GPIO interrupt flow), analog pressure transducer (ADC with voltage divider/calibration), MPU6050 (I2C accelerometer vibration magnitude), and float switch (GPIO digital pull-up).
2. **FastAPI Backend Integration:** Wrap a singleton `SmartWaterPredictor` instance inside a REST/WebSocket service (e.g., `POST /predict`, `POST /reset-buffer`, `GET /metrics`), maintaining per-device rolling buffers keyed by `device_id`.
3. **Database Integration:** Store raw sensor telemetry, engineered features, predictions, confidence scores, and maintenance acknowledgments in PostgreSQL/TimescaleDB or SQLite for historical dashboards and periodic model retraining.

---

## Limitations & Improvements

- **Synthetic dataset:** All readings are `Synthetic_Adapted`. Real pipeline noise, sensor drift, ambient vibration, temperature effects, and varying water demand profiles require physical ESP32 field data collection and retraining.
- **Detection vs. forecasting:** The current models **detect and classify existing faults** from current and recent (5-reading) sensor windows. **Forecasting future failures before onset** requires continuous long-horizon historical data recorded *prior* to failure events (e.g., survival/time-to-failure labels and degradation trends).
- **Leak localization accuracy:** Distinguishing `Section A`, `Section B`, and `Section C` using only single-point flow/pressure/vibration sensors yields 77.5% accuracy on held-out leak rows (`n=80`). Adding distributed pressure/acoustic sensors along the pipe will substantially improve spatial localization.
- **Advisory-only recommendations:** Maintenance guidance does **not** automatically actuate pumps or solenoid valves; human verification is required before physical isolation.
- **Subtle low-risk leaks:** Additional training runs covering borderline low-severity leaks (like `RUN058`) and multi-sensor calibration will improve recall on early-stage small leaks.
