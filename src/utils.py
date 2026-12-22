"""Shared utility helpers for configuration, logging, paths, and serialization."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the root directory of the SmartWaterML project."""
    return Path(__file__).resolve().parent.parent


def resolve_path(relative_or_abs: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the project root if it is not absolute."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else get_project_root()
    return root / path


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    path = resolve_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration structure in {path}")
    return config


def setup_logging(
    log_file: str | Path = "logs/smart_water_ml.log",
    level: str = "INFO",
    logger_name: str = "SmartWaterML",
) -> logging.Logger:
    """Configure and return a project logger with console and file handlers."""
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    resolved_log = resolve_path(log_file)
    resolved_log.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(resolved_log, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger


def ensure_directories(paths: list[str | Path]) -> None:
    """Create directories if they do not already exist."""
    for item in paths:
        resolve_path(item).mkdir(parents=True, exist_ok=True)


def save_joblib(obj: Any, path: str | Path) -> Path:
    """Persist a Python object or model artifact using joblib."""
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target)
    return target


def load_joblib(path: str | Path) -> Any:
    """Load a persisted artifact using joblib."""
    target = resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    return joblib.load(target)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalars, arrays, and pathlib Paths."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def save_json(data: dict[str, Any] | list[Any], path: str | Path) -> Path:
    """Write structured data to a JSON file."""
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, cls=_NumpyEncoder)
    return target


def load_json(path: str | Path) -> Any:
    """Read structured data from a JSON file."""
    target = resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"JSON file not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def derive_leak_status_from_fault(
    fault_type: str, mapping: dict[str, int] | None = None
) -> int:
    """Derive binary Leak_Status (0/1) from predicted Fault_Type."""
    leak_map = mapping or {
        "Normal": 0,
        "Small Leak": 1,
        "Burst": 1,
        "Blockage": 0,
        "Low Tank": 0,
    }
    if fault_type not in leak_map:
        raise ValueError(f"Unknown fault type for leak status mapping: {fault_type!r}")
    return int(leak_map[fault_type])
