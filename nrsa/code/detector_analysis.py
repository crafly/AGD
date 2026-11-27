from __future__ import annotations

import argparse
import itertools
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alternative_stratification_analysis import load_extended_data
from common import (
    FIGURE_DIR,
    METRICS,
    METRIC_LABELS,
    ROOT,
    STAT_MEASURE,
    TABLE_DIR,
    VALIDATION_DIR,
    build_equivalence,
    compute_metrics,
    ensure_dirs,
    write_json,
)


BOOTSTRAPS = 10_000
BOOTSTRAP_ALPHA = 0.05
RANDOM_SEED = 20260908
PRIMARY_METRIC = "median"
NUMERIC_EQUALITY_TOLERANCE = 1e-12

FACTORS = {
    "AG_ECO3": "AG_ECO3 ecological regions (3)",
    "AG_ECO9": "AG_ECO9 ecological regions (9)",
    "MAJ_BASIN": "Major basins (16)",
    "HUC2": "HUC2 hydrologic regions (21)",
    "EPA_REG": "EPA administrative regions (10)",
    "PROTOCOL": "Sampling protocol (2)",
}
FACTOR_ORDER = tuple(FACTORS)
FACTOR_PAIRS = tuple(itertools.combinations(FACTOR_ORDER, 2))

INTERACTION_LABELS = {
    "nonlinear_weakening": "Nonlinear weakening",
    "univariate_weakening": "Univariate weakening",
    "single_factor_equivalence": "Single-factor equivalence",
    "bivariate_enhancement": "Bivariate enhancement",
    "independent": "Independent",
    "nonlinear_enhancement": "Nonlinear enhancement",
    "not_estimable": "Not estimable",
    "not_fully_supported": "Not fully supported by the 90% interval",
}


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def factor_codes(data: pd.DataFrame) -> dict[str, np.ndarray]:
    codes = {}
    for factor in FACTOR_ORDER:
        if data[factor].isna().any():
            raise AssertionError(f"Factor {factor} contains missing labels.")
        codes[factor] = pd.factorize(data[factor].astype(str), sort=True)[0].astype(np.int32)
    return codes


def make_joint_codes(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    pairs = pd.MultiIndex.from_arrays([first, second])
    return pd.factorize(pairs, sort=True)[0].astype(np.int32)


def count_diagnostics(labels: np.ndarray) -> tuple[int, int]:
    counts = np.bincount(labels)
    counts = counts[counts > 0]
    return int(len(counts)), int(counts.min())


def percentile_summary(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {
            "bootstrap_mean": np.nan,
            "ci90_lower": np.nan,
            "ci90_upper": np.nan,
            "valid_bootstraps": 0,
        }
    low, high = np.quantile(finite, [BOOTSTRAP_ALPHA, 1 - BOOTSTRAP_ALPHA])
    return {
        "bootstrap_mean": float(np.mean(finite)),
        "ci90_lower": float(low),
        "ci90_upper": float(high),
        "valid_bootstraps": int(len(finite)),
    }


def point_interaction_type(single_1: float, single_2: float, joint: float) -> str:
    if not np.all(np.isfinite([single_1, single_2, joint])):
        return "not_estimable"
    lower = min(single_1, single_2)
    upper = max(single_1, single_2)
    total = single_1 + single_2
    tol = NUMERIC_EQUALITY_TOLERANCE
    if joint < lower - tol:
        return "nonlinear_weakening"
    if abs(joint - lower) <= tol or abs(joint - upper) <= tol:
        return "single_factor_equivalence"
    if joint < upper - tol:
        return "univariate_weakening"
    if abs(joint - total) <= tol:
        return "independent"
    if joint < total - tol:
        return "bivariate_enhancement"
    return "nonlinear_enhancement"


def bootstrap_supported_type(
    point_type: str,
    min_summary: dict[str, float | int],
    max_summary: dict[str, float | int],
    sum_summary: dict[str, float | int],
    difference_from_sum: np.ndarray,
) -> str:
    if point_type == "not_estimable" or not all(
        summary["valid_bootstraps"] for summary in (min_summary, max_summary, sum_summary)
    ):
        return "not_estimable"

    min_low, min_high = min_summary["ci90_lower"], min_summary["ci90_upper"]
    max_low, max_high = max_summary["ci90_lower"], max_summary["ci90_upper"]
    sum_low, sum_high = sum_summary["ci90_lower"], sum_summary["ci90_upper"]
    supported = {
        "nonlinear_weakening": min_high < 0,
        "univariate_weakening": min_low > 0 and max_high < 0,
        "bivariate_enhancement": max_low > 0 and sum_high < 0,
        "nonlinear_enhancement": sum_low > 0,
    }
    if point_type == "independent":
        finite = difference_from_sum[np.isfinite(difference_from_sum)]
        supported[point_type] = bool(np.all(np.abs(finite) <= NUMERIC_EQUALITY_TOLERANCE))
    return point_type if supported.get(point_type, False) else "not_fully_supported"


def observed_factor_metrics(
    y: np.ndarray,
    codes: dict[str, np.ndarray],
    joint_codes: dict[tuple[str, str], np.ndarray],
) -> tuple[dict[str, dict[str, float]], dict[tuple[str, str], dict[str, float]], pd.DataFrame]:
    singles = {factor: compute_metrics(y, labels) for factor, labels in codes.items()}
    joints = {pair: compute_metrics(y, labels) for pair, labels in joint_codes.items()}
    rows = []
    for factor, values in singles.items():
        strata_count, minimum_n = count_diagnostics(codes[factor])
        for metric, value in values.items():
            rows.append({
                "scheme_type": "single_factor",
                "factor_1": factor,
                "factor_2": "",
                "scheme": factor,
                "scheme_label": FACTORS[factor],
                "strata_count": strata_count,
                "minimum_stratum_n": minimum_n,
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "value": value,
                "estimable": bool(np.isfinite(value)),
            })
    for pair, values in joints.items():
        strata_count, minimum_n = count_diagnostics(joint_codes[pair])
        scheme = f"{pair[0]}_X_{pair[1]}"
        for metric, value in values.items():
            rows.append({
                "scheme_type": "joint_factor",
                "factor_1": pair[0],
                "factor_2": pair[1],
                "scheme": scheme,
                "scheme_label": f"{FACTORS[pair[0]]} × {FACTORS[pair[1]]}",
                "strata_count": strata_count,
                "minimum_stratum_n": minimum_n,
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "value": value,
                "estimable": bool(np.isfinite(value)),
            })
    return singles, joints, pd.DataFrame(rows)


def paired_bootstrap(
    y: np.ndarray,
    codes: dict[str, np.ndarray],
    joint_codes: dict[tuple[str, str], np.ndarray],
    bootstraps: int,
    seed: int,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    factor_index = {factor: index for index, factor in enumerate(FACTOR_ORDER)}
    ed_distributions = np.full((len(FACTOR_PAIRS), len(METRICS), bootstraps), np.nan, dtype=float)
    id_distributions = np.full((len(FACTOR_PAIRS), 3, len(METRICS), bootstraps), np.nan, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    progress_interval = max(1, bootstraps // 20)

    for b in range(bootstraps):
        sample = rng.integers(0, n, size=n)
        sample_y = y[sample]
        factor_values = [
            np.fromiter(compute_metrics(sample_y, codes[factor][sample]).values(), dtype=float)
            for factor in FACTOR_ORDER
        ]

        for pair_index, pair in enumerate(FACTOR_PAIRS):
            joint = np.fromiter(compute_metrics(sample_y, joint_codes[pair][sample]).values(), dtype=float)
            first = factor_values[factor_index[pair[0]]]
            second = factor_values[factor_index[pair[1]]]
            ed_distributions[pair_index, :, b] = first - second
            id_distributions[pair_index, 0, :, b] = joint - np.minimum(first, second)
            id_distributions[pair_index, 1, :, b] = joint - np.maximum(first, second)
            id_distributions[pair_index, 2, :, b] = joint - (first + second)

        if show_progress and ((b + 1) % progress_interval == 0 or b + 1 == bootstraps):
            print(f"Detector paired bootstrap: {b + 1:,}/{bootstraps:,}")

    attempts = fill_cv_bootstraps(y, codes, joint_codes, ed_distributions, id_distributions, rng)
    return ed_distributions, id_distributions, attempts


def fill_cv_bootstraps(
    y: np.ndarray,
    codes: dict[str, np.ndarray],
    joint_codes: dict[tuple[str, str], np.ndarray],
    ed: np.ndarray,
    interaction: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    cv_position = METRICS.index("cv")
    ed_cv = ed[:, cv_position, :]
    id_cv = interaction[:, :, cv_position, :]
    bootstraps = ed_cv.shape[-1]
    counts = np.zeros((len(FACTOR_PAIRS), 2), dtype=int)
    attempts = np.full_like(counts, bootstraps)

    # Retain draws in order and use the same draw for all three ID contrasts.
    for index in range(len(FACTOR_PAIRS)):
        ed_valid = ed_cv[index, np.isfinite(ed_cv[index])]
        id_valid = id_cv[index][:, np.isfinite(id_cv[index]).all(axis=0)]
        counts[index] = (ed_valid.size, id_valid.shape[-1])
        ed_cv[index, :ed_valid.size] = ed_valid
        ed_cv[index, ed_valid.size:] = np.nan
        id_cv[index, :, :id_valid.shape[-1]] = id_valid
        id_cv[index, :, id_valid.shape[-1]:] = np.nan

    while np.any(counts < bootstraps):
        draw = rng.integers(0, len(y), size=len(y))
        values = y[draw]
        singles = {
            factor: STAT_MEASURE.cv(len(y), build_equivalence(labels[draw]), values)
            for factor, labels in codes.items()
        }
        for index in np.flatnonzero(np.any(counts < bootstraps, axis=1)):
            pair = FACTOR_PAIRS[index]
            first, second = (singles[factor] for factor in pair)
            valid_singles = np.isfinite(first) and np.isfinite(second)
            ed_count, id_count = counts[index]
            attempts[index] += counts[index] < bootstraps
            if ed_count < bootstraps and valid_singles:
                ed_cv[index, ed_count] = first - second
                counts[index, 0] += 1
            if id_count < bootstraps and valid_singles:
                joint = STAT_MEASURE.cv(len(y), build_equivalence(joint_codes[pair][draw]), values)
                if np.isfinite(joint):
                    id_cv[index, :, id_count] = (
                        joint - min(first, second), joint - max(first, second), joint - (first + second),
                    )
                    counts[index, 1] += 1
        if np.any((counts < bootstraps) & (attempts >= 10 * bootstraps)):
            raise RuntimeError("Unable to obtain the requested number of defined CV bootstrap draws.")
    return attempts


def ecology_detector_results(
    singles: dict[str, dict[str, float]],
    distributions: np.ndarray,
    bootstraps: int,
    seed: int,
    cv_attempts: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for pair_index, (first_factor, second_factor) in enumerate(FACTOR_PAIRS):
        for metric_position, metric in enumerate(METRICS):
            first = singles[first_factor][metric]
            second = singles[second_factor][metric]
            difference = first - second
            summary = percentile_summary(distributions[pair_index, metric_position])
            low = summary["ci90_lower"]
            high = summary["ci90_upper"]
            if not np.isfinite(difference) or not np.isfinite(low) or not np.isfinite(high):
                stronger = "not_estimable"
                significant = False
            elif low > 0:
                stronger = first_factor
                significant = True
            elif high < 0:
                stronger = second_factor
                significant = True
            else:
                stronger = "no_significant_difference"
                significant = False
            rows.append({
                "factor_1": first_factor,
                "factor_2": second_factor,
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "ssh_factor_1": first,
                "ssh_factor_2": second,
                "ed_difference_factor_1_minus_factor_2": difference,
                **summary,
                "significant_90": significant,
                "stronger_factor": stronger,
                "bootstraps": bootstraps,
                "bootstrap_draw_attempts": int(cv_attempts[pair_index]) if metric == "cv" else bootstraps,
                "random_seed": seed,
                "bootstrap_design": "paired ordinary site-level bootstrap",
            })
    return pd.DataFrame(rows)


def interaction_detector_results(
    singles: dict[str, dict[str, float]],
    joints: dict[tuple[str, str], dict[str, float]],
    distributions: np.ndarray,
    bootstraps: int,
    seed: int,
    equivalent_factors: dict[tuple[str, str], tuple[str, ...]],
    cv_attempts: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for pair_index, pair in enumerate(FACTOR_PAIRS):
        for metric_position, metric in enumerate(METRICS):
            first = singles[pair[0]][metric]
            second = singles[pair[1]][metric]
            joint = joints[pair][metric]
            minimum = min(first, second)
            maximum = max(first, second)
            total = first + second
            min_summary = percentile_summary(distributions[pair_index, 0, metric_position])
            max_summary = percentile_summary(distributions[pair_index, 1, metric_position])
            sum_summary = percentile_summary(distributions[pair_index, 2, metric_position])
            point_type = point_interaction_type(first, second, joint)
            is_structural_sfe = point_type == "single_factor_equivalence" and bool(equivalent_factors[pair])
            if is_structural_sfe:
                supported_type = point_type
                support_basis = "identical_partition"
                supported_label = "Single-factor equivalence (identical partition)"
            else:
                supported_type = bootstrap_supported_type(
                    point_type, min_summary, max_summary, sum_summary,
                    distributions[pair_index, 2, metric_position],
                )
                support_basis = "bootstrap" if supported_type == point_type != "not_estimable" else "none"
                supported_label = INTERACTION_LABELS[supported_type]
            rows.append({
                "factor_1": pair[0],
                "factor_2": pair[1],
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "ssh_factor_1": first,
                "ssh_factor_2": second,
                "ssh_joint": joint,
                "min_single": minimum,
                "max_single": maximum,
                "sum_single": total,
                "joint_minus_min": joint - minimum,
                "joint_minus_min_ci90_lower": min_summary["ci90_lower"],
                "joint_minus_min_ci90_upper": min_summary["ci90_upper"],
                "joint_minus_max": joint - maximum,
                "joint_minus_max_ci90_lower": max_summary["ci90_lower"],
                "joint_minus_max_ci90_upper": max_summary["ci90_upper"],
                "joint_minus_sum": joint - total,
                "joint_minus_sum_ci90_lower": sum_summary["ci90_lower"],
                "joint_minus_sum_ci90_upper": sum_summary["ci90_upper"],
                "valid_bootstraps_min": min_summary["valid_bootstraps"],
                "valid_bootstraps_max": max_summary["valid_bootstraps"],
                "valid_bootstraps_sum": sum_summary["valid_bootstraps"],
                "point_interaction_type": point_type,
                "point_interaction_label": INTERACTION_LABELS[point_type],
                "bootstrap_supported_type": supported_type,
                "bootstrap_supported_label": supported_label,
                "support_basis": support_basis,
                "structurally_equivalent_factors": "|".join(equivalent_factors[pair]),
                "bootstraps": bootstraps,
                "bootstrap_draw_attempts": int(cv_attempts[pair_index]) if metric == "cv" else bootstraps,
                "random_seed": seed,
                "bootstrap_design": "paired ordinary site-level bootstrap",
            })
    return pd.DataFrame(rows)


def run_analysis(
    data: pd.DataFrame,
    bootstraps: int = BOOTSTRAPS,
    seed: int = RANDOM_SEED,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if bootstraps < 1:
        raise ValueError("bootstraps must be positive")
    y = data["PCT_SAFN"].to_numpy(float)
    codes = factor_codes(data)
    joints = {pair: make_joint_codes(codes[pair[0]], codes[pair[1]]) for pair in FACTOR_PAIRS}
    # Each joint partition refines both factors, so equal stratum counts imply identical membership.
    strata_counts = {factor: len(np.unique(labels)) for factor, labels in codes.items()}
    equivalent_factors = {
        pair: tuple(factor for factor in pair if strata_counts[factor] == len(np.unique(labels)))
        for pair, labels in joints.items()
    }
    singles, joint_metrics, factor_results = observed_factor_metrics(y, codes, joints)
    ed_distributions, id_distributions, attempts = paired_bootstrap(
        y,
        codes,
        joints,
        bootstraps=bootstraps,
        seed=seed,
        show_progress=show_progress,
    )
    ecology = ecology_detector_results(singles, ed_distributions, bootstraps, seed, attempts[:, 0])
    interaction = interaction_detector_results(
        singles, joint_metrics, id_distributions, bootstraps, seed, equivalent_factors, attempts[:, 1]
    )
    return factor_results, ecology, interaction
