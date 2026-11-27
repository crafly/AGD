from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


METRIC_NAMES = ("mode", "shannon", "complementary_entropy", "gini")


@dataclass(frozen=True)
class MetricResult:
    metric: str
    raw_statistic_name: str
    raw_statistic: float
    denominator_name: str
    denominator: float
    ssh: float
    boundary_case: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_counts(counts: np.ndarray) -> np.ndarray:
    values = np.asarray(counts, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("counts must be a two-dimensional strata-by-category table")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must be finite and nonnegative")
    if values.sum() <= 0:
        raise ValueError("counts must contain at least one observation")
    return values[values.sum(axis=1) > 0]


def _mode_set(vector: np.ndarray, atol: float = 1e-12) -> frozenset[int]:
    maximum = float(np.max(vector))
    return frozenset(np.flatnonzero(np.isclose(vector, maximum, rtol=0.0, atol=atol)).tolist())


def mode_ssh(counts: np.ndarray, tie_policy: str = "set_equality") -> MetricResult:
    values = _validate_counts(counts)
    if tie_policy != "set_equality":
        raise ValueError("Only coding-invariant set_equality mode ties are supported")
    row_totals = values.sum(axis=1)
    total = float(row_totals.sum())
    global_modes = _mode_set(values.sum(axis=0))
    differs = np.array([_mode_set(row) != global_modes for row in values], dtype=float)
    c_psi = float(np.dot(row_totals / total, differs))
    return MetricResult(
        metric="mode",
        raw_statistic_name="C_psi",
        raw_statistic=c_psi,
        denominator_name="identity",
        denominator=1.0,
        ssh=c_psi,
    )


def shannon_ssh(counts: np.ndarray) -> MetricResult:
    values = _validate_counts(counts)
    row_totals = values.sum(axis=1)
    total = float(row_totals.sum())
    probabilities = np.divide(
        values,
        row_totals[:, None],
        out=np.zeros_like(values),
        where=row_totals[:, None] > 0,
    )
    terms = np.zeros_like(probabilities)
    positive = probabilities > 0
    terms[positive] = probabilities[positive] * np.log(probabilities[positive])
    c_h = float(-np.dot(row_totals / total, terms.sum(axis=1)))
    global_probabilities = values.sum(axis=0) / total
    global_positive = global_probabilities > 0
    h_global = float(
        -np.sum(global_probabilities[global_positive] * np.log(global_probabilities[global_positive]))
    )
    if h_global == 0.0:
        return MetricResult("shannon", "C_H", c_h, "H_global", h_global, 0.0, "single_category")
    return MetricResult("shannon", "C_H", c_h, "H_global", h_global, 1.0 - c_h / h_global)


def complementary_entropy_ssh(counts: np.ndarray) -> MetricResult:
    """Complementary-entropy SSH from the final paper, Eqs. (7) and (15).

    The denominator is the complementary entropy of the trivial, unstratified
    partition ``{Y}``, not a fixed-stratum-size reference table.  The formula is
    kept literal even though it makes the index depend on the number and sizes
    of strata under equal within-stratum category proportions; that consequence
    is documented in ``PAPER_METHOD_MISMATCH_AUDIT.md``.
    """
    values = _validate_counts(counts)
    row_totals = values.sum(axis=1)
    total = float(row_totals.sum())
    ce = float(np.sum(values * (row_totals[:, None] - values)) / (total**2))
    global_counts = values.sum(axis=0)
    ce_unstratified = float(np.sum(global_counts * (total - global_counts)) / (total**2))
    if ce_unstratified == 0.0:
        return MetricResult(
            "complementary_entropy",
            "CE",
            ce,
            "CE_unstratified",
            ce_unstratified,
            0.0,
            "single_category",
        )
    return MetricResult(
        "complementary_entropy",
        "CE",
        ce,
        "CE_unstratified",
        ce_unstratified,
        1.0 - ce / ce_unstratified,
    )


def gini_ssh(counts: np.ndarray) -> MetricResult:
    values = _validate_counts(counts)
    row_totals = values.sum(axis=1)
    total = float(row_totals.sum())
    probabilities = values / row_totals[:, None]
    row_gini = 1.0 - np.square(probabilities).sum(axis=1)
    c_g = float(np.dot(row_totals / total, row_gini))
    global_probabilities = values.sum(axis=0) / total
    g_global = float(1.0 - np.square(global_probabilities).sum())
    if g_global == 0.0:
        return MetricResult("gini", "C_G", c_g, "G_global", g_global, 0.0, "single_category")
    return MetricResult("gini", "C_G", c_g, "G_global", g_global, 1.0 - c_g / g_global)


def calculate_all(
    counts: np.ndarray,
    mode_tie_policy: str = "set_equality",
) -> Mapping[str, MetricResult]:
    results = [
        mode_ssh(counts, tie_policy=mode_tie_policy),
        shannon_ssh(counts),
        complementary_entropy_ssh(counts),
        gini_ssh(counts),
    ]
    return {result.metric: result for result in results}
