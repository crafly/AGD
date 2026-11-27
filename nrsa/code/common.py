from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
VALIDATION_DIR = ROOT / "results" / "validation"
METRICS = ("mean", "median", "qstatistics", "cv", "iqr")
METRIC_LABELS = {
    "mean": "Mean SSH",
    "median": "Median SSH",
    "qstatistics": "q",
    "cv": "CV-SSH",
    "iqr": "IQR-SSH",
}
EXPECTED = {
    "AG_ECO3": {
        "mean": 0.3555051558,
        "median": 0.5718015666,
        "qstatistics": 0.2738492543,
        "cv": 0.1712165242,
        "iqr": 0.2940764980,
    },
    "AG_ECO9": {
        "mean": 0.3555051558,
        "median": 0.5344956484,
        "qstatistics": 0.3254103217,
        "cv": 0.1700799155,
        "iqr": 0.3166227251,
    },
}


def ensure_dirs() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, TABLE_DIR, FIGURE_DIR, VALIDATION_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_stat_measure():
    """Load the project's shared stat_measure(2).py module."""
    path = Path(__file__).with_name("stat_measure(2).py")
    spec = importlib.util.spec_from_file_location("stat_measure_2", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STAT_MEASURE = load_stat_measure()


def build_equivalence(labels: np.ndarray) -> list[np.ndarray]:
    labels = np.asarray(labels)
    return [np.flatnonzero(labels == value) for value in sorted(pd.unique(labels))]


def compute_metrics(y: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    eq = build_equivalence(np.asarray(labels))
    n = len(y)
    return {name: float(getattr(STAT_MEASURE, name)(n, eq, y)) for name in METRICS}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_unique_sites() -> pd.DataFrame:
    path = PROCESSED_DIR / "nrsa2324_unique_sites.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run prepare_nrsa2324.py first: {path}")
    return pd.read_csv(path, parse_dates=["DATE_COL"])

