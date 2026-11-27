from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class BaselineResult:
    method: str
    raw_statistic_name: str
    raw_statistic: float
    normalization_denominator_name: str
    normalization_denominator: float
    normalized_statistic_name: str
    normalized_statistic: float
    boundary_case: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _counts(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 2 or out.shape[1] < 2:
        raise ValueError("counts must be a strata-by-category table")
    if not np.isfinite(out).all() or (out < 0).any() or out.sum() <= 0:
        raise ValueError("counts must be finite, nonnegative, and nonempty")
    return out[out.sum(axis=1) > 0]


def _entropy(probabilities: np.ndarray) -> float:
    positive = np.asarray(probabilities, dtype=float)
    positive = positive[positive > 0]
    return float(-np.sum(positive * np.log2(positive)))


def information_consistency_nominal(counts: np.ndarray) -> dict[str, float | str | None]:
    """Bai et al. (2023), nominal relative-entropy SSH, Eq. (1).

    I_N(d,s) = I(d,s)/H(d) = [H(d)-H(d|s)]/H(d).
    All entropies use log2. The ratio is log-base invariant.
    """
    values = _counts(counts)
    row_totals = values.sum(axis=1)
    total = float(row_totals.sum())
    h_d = _entropy(values.sum(axis=0) / total)
    h_d_given_s = 0.0
    for row, size in zip(values, row_totals, strict=True):
        h_d_given_s += float(size / total) * _entropy(row / size)
    mutual_information = h_d - h_d_given_s
    # Remove harmless cancellation around independence without masking real negatives.
    if abs(mutual_information) < 1e-14:
        mutual_information = 0.0
    if h_d == 0.0:
        normalized = float("nan")
        boundary = "zero_target_entropy_ratio_undefined"
    else:
        normalized = mutual_information / h_d
        boundary = None
    return {
        "method": "information_consistency_Bai2023",
        "raw_statistic_name": "I_d_s",
        "raw_statistic": mutual_information,
        "H_d": h_d,
        "H_d_given_s": h_d_given_s,
        "normalization_denominator_name": "H_d",
        "normalization_denominator": h_d,
        "normalized_statistic_name": "I_N",
        "normalized_statistic": normalized,
        "boundary_case": boundary,
    }


def unit_explanatory_power_nominal(counts: np.ndarray) -> dict[str, float | str | None]:
    """Bai et al. (2026), nominal unit explanatory power, Eq. (1).

    B_N(d,s) = R_N(d,s)/H(s), with R_N equal to nominal relative-entropy SSH.
    """
    values = _counts(counts)
    base = information_consistency_nominal(values)
    row_totals = values.sum(axis=1)
    h_s = _entropy(row_totals / row_totals.sum())
    r_n = float(base["normalized_statistic"])
    if h_s == 0.0:
        b_n = float("inf")
        boundary = "single_stratum_paper_states_UEP_approaches_infinity"
    else:
        b_n = r_n / h_s
        boundary = base["boundary_case"]
    return {
        "method": "unit_explanatory_power_Bai2026",
        "raw_statistic_name": "R_N",
        "raw_statistic": r_n,
        "I_d_s": float(base["raw_statistic"]),
        "H_d": float(base["H_d"]),
        "H_d_given_s": float(base["H_d_given_s"]),
        "H_s": h_s,
        "normalization_denominator_name": "H_s",
        "normalization_denominator": h_s,
        "normalized_statistic_name": "B_N",
        "normalized_statistic": b_n,
        "boundary_case": boundary,
    }


def _neighbor_sum(adjacency, values: np.ndarray) -> np.ndarray:
    result = adjacency @ np.asarray(values, dtype=float)
    return np.asarray(result, dtype=float)


def _resident_spatial_components(
    block_counts: np.ndarray,
    stratum_codes: np.ndarray,
    adjacency,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared exact local counts for SRS-GD and SWMI.

    The expensive neighborhood aggregation is performed once per stratum and is
    reused by both methods. This changes no formula; it only avoids duplicate work.
    """
    counts = np.asarray(block_counts, dtype=float)
    codes = np.asarray(stratum_codes, dtype=np.int64)
    if counts.ndim != 2 or len(codes) != len(counts):
        raise ValueError("block_counts and stratum_codes do not align")
    populations = counts.sum(axis=1)
    neighbor_population = _neighbor_sum(adjacency, populations)
    local_size = populations + neighbor_population
    local_positive = np.zeros(len(counts), dtype=float)
    same_joint_neighbors = np.zeros_like(counts)
    n_strata = int(codes.max()) + 1
    for stratum in range(n_strata):
        mask = codes == stratum
        source = np.zeros_like(counts)
        source[mask] = counts[mask]
        local_by_stratum = source + _neighbor_sum(adjacency, source)
        pure = np.count_nonzero(local_by_stratum > 0, axis=1) == 1
        local_positive += np.where(pure, local_by_stratum.sum(axis=1), 0.0)
        # N_i excludes the focal resident but includes other co-located residents.
        same_joint_neighbors[mask] = np.maximum(local_by_stratum[mask] - 1.0, 0.0)
    neighbor_denominator = local_size - 1.0
    return counts, populations, local_positive, same_joint_neighbors, neighbor_denominator


def swmi_resident_block_exact(
    block_counts: np.ndarray,
    stratum_codes: np.ndarray,
    adjacency,
) -> dict[str, float | int | str | None]:
    """Exact aggregation of SWMI Eqs. (2)--(12) over residents.

    A resident is an observation. Residents in the same Census block are co-located;
    block k-order adjacency induces cross-block neighbors. The formula is evaluated
    analytically from block-category counts, without expanding 2.7M rows and without
    replacing a block's category distribution by its mode.
    """
    codes = np.asarray(stratum_codes, dtype=np.int64)
    counts, _, _, same_joint_neighbors, neighbor_denominator = _resident_spatial_components(
        block_counts, codes, adjacency
    )
    denominator = neighbor_denominator[:, None]
    n_strata = int(codes.max()) + 1
    weights = np.divide(
        same_joint_neighbors,
        denominator,
        out=np.zeros_like(same_joint_neighbors),
        where=denominator > 0,
    )
    weighted_joint_mass = np.zeros((n_strata, counts.shape[1]), dtype=float)
    for category in range(counts.shape[1]):
        weighted_joint_mass[:, category] = np.bincount(
            codes,
            weights=counts[:, category] * weights[:, category],
            minlength=n_strata,
        )
    mass_total = float(weighted_joint_mass.sum())
    zero_denominator_residents = int(counts[denominator[:, 0] <= 0].sum())
    if mass_total == 0.0:
        return {
            "method": "SWMI_Zhang2026",
            "raw_statistic_name": "I_w",
            "raw_statistic": float("nan"),
            "H_w_X": float("nan"),
            "H_w_Y": float("nan"),
            "H_w_XY": float("nan"),
            "H_w_Y_given_X": float("nan"),
            "normalization_denominator_name": "H_w_Y",
            "normalization_denominator": float("nan"),
            "normalized_statistic_name": "Q",
            "normalized_statistic": float("nan"),
            "sum_spatial_weights": 0.0,
            "zero_neighbor_denominator_residents": zero_denominator_residents,
            "boundary_case": "all_spatial_autocorrelation_weights_zero",
        }
    joint = weighted_joint_mass / mass_total
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    h_x = _entropy(px)
    h_y = _entropy(py)
    h_xy = _entropy(joint.ravel())
    iw = h_x + h_y - h_xy
    if abs(iw) < 1e-14:
        iw = 0.0
    conditional = h_xy - h_x
    if h_y == 0.0:
        q = float("nan")
        boundary = "zero_weighted_target_entropy_ratio_undefined"
    else:
        q = iw / h_y
        boundary = None
    return {
        "method": "SWMI_Zhang2026",
        "raw_statistic_name": "I_w",
        "raw_statistic": iw,
        "H_w_X": h_x,
        "H_w_Y": h_y,
        "H_w_XY": h_xy,
        "H_w_Y_given_X": conditional,
        "normalization_denominator_name": "H_w_Y",
        "normalization_denominator": h_y,
        "normalized_statistic_name": "Q",
        "normalized_statistic": q,
        "sum_spatial_weights": mass_total,
        "zero_neighbor_denominator_residents": zero_denominator_residents,
        "boundary_case": boundary,
    }


def srs_gd_resident_block_exact(
    block_counts: np.ndarray,
    stratum_codes: np.ndarray,
    adjacency,
) -> tuple[dict[str, float | int | str | None], np.ndarray]:
    """SRS factor detector Eqs. (2)--(4), aggregated exactly over residents.

    C(x) contains the focal block and its k-order adjacent blocks. Every resident
    in a block therefore has the same local approximation quality gamma_b.
    """
    codes = np.asarray(stratum_codes, dtype=np.int64)
    counts, populations, local_positive, _, neighbor_denominator = _resident_spatial_components(
        block_counts, codes, adjacency
    )
    local_size = neighbor_denominator + 1.0
    gamma = np.divide(local_positive, local_size, out=np.zeros_like(local_size), where=local_size > 0)
    total_population = float(populations.sum())
    d_value = float(np.dot(populations, gamma) / total_population)
    gamma_sum_over_residents = float(np.dot(populations, gamma))
    if gamma_sum_over_residents == 0.0:
        se = 0.0
        se_ratio = 0.0
        boundary = "all_local_approximation_qualities_zero"
    else:
        normalized_gamma = gamma / gamma_sum_over_residents
        positive = normalized_gamma > 0
        se = float(
            -np.sum(
                populations[positive]
                * normalized_gamma[positive]
                * np.log2(normalized_gamma[positive])
            )
        )
        se_max = float(np.log2(total_population))
        se_ratio = se / se_max if se_max > 0 else float("nan")
        boundary = None
    result = {
        "method": "SRS_GD_Bai2022",
        "raw_statistic_name": "D_and_SE",
        "raw_statistic": d_value,
        "D": d_value,
        "SE": se,
        "SE_max_log2_N": float(np.log2(total_population)) if total_population > 0 else float("nan"),
        "SE_fraction_of_max_auxiliary": se_ratio,
        "normalization_denominator_name": "identity_for_D",
        "normalization_denominator": 1.0,
        "normalized_statistic_name": "D",
        "normalized_statistic": d_value,
        "minimum_local_gamma": float(gamma.min()),
        "maximum_local_gamma": float(gamma.max()),
        "boundary_case": boundary,
    }
    return result, gamma


def spatial_baselines_from_components(
    block_counts: np.ndarray,
    stratum_codes: np.ndarray,
    populations: np.ndarray,
    local_positive: np.ndarray,
    same_joint_neighbors: np.ndarray,
    neighbor_denominator: np.ndarray,
) -> tuple[dict[str, float | int | str | None], np.ndarray, dict[str, float | int | str | None]]:
    """Finalize the two paper formulas from exact resident-neighborhood components."""
    codes = np.asarray(stratum_codes, dtype=np.int64)
    counts = np.asarray(block_counts, dtype=float)
    populations = np.asarray(populations, dtype=float)
    # Finalize SRS-GD directly from the shared components.
    local_size = neighbor_denominator + 1.0
    gamma = np.divide(local_positive, local_size, out=np.zeros_like(local_size), where=local_size > 0)
    total_population = float(populations.sum())
    d_value = float(np.dot(populations, gamma) / total_population)
    gamma_sum = float(np.dot(populations, gamma))
    if gamma_sum == 0.0:
        se, se_ratio, srs_boundary = 0.0, 0.0, "all_local_approximation_qualities_zero"
    else:
        gamma_n = gamma / gamma_sum
        positive = gamma_n > 0
        se = float(-np.sum(populations[positive] * gamma_n[positive] * np.log2(gamma_n[positive])))
        se_ratio = se / np.log2(total_population) if total_population > 1 else float("nan")
        srs_boundary = None
    srs = {
        "method": "SRS_GD_Bai2022", "raw_statistic_name": "D_and_SE",
        "raw_statistic": d_value, "D": d_value, "SE": se,
        "SE_max_log2_N": float(np.log2(total_population)),
        "SE_fraction_of_max_auxiliary": se_ratio,
        "normalization_denominator_name": "identity_for_D", "normalization_denominator": 1.0,
        "normalized_statistic_name": "D", "normalized_statistic": d_value,
        "minimum_local_gamma": float(gamma.min()), "maximum_local_gamma": float(gamma.max()),
        "boundary_case": srs_boundary,
    }

    # Finalize SWMI directly from the same local joint counts.
    weights = np.divide(
        same_joint_neighbors,
        neighbor_denominator[:, None],
        out=np.zeros_like(same_joint_neighbors, dtype=float),
        where=neighbor_denominator[:, None] > 0,
    )
    n_strata = int(codes.max()) + 1
    joint_mass = np.zeros((n_strata, counts.shape[1]), dtype=float)
    for category in range(counts.shape[1]):
        joint_mass[:, category] = np.bincount(
            codes, weights=counts[:, category] * weights[:, category], minlength=n_strata
        )
    mass_total = float(joint_mass.sum())
    zero_residents = int(counts[neighbor_denominator <= 0].sum())
    if mass_total == 0.0:
        swmi = {
            "method": "SWMI_Zhang2026", "raw_statistic_name": "I_w",
            "raw_statistic": float("nan"), "H_w_X": float("nan"), "H_w_Y": float("nan"),
            "H_w_XY": float("nan"), "H_w_Y_given_X": float("nan"),
            "normalization_denominator_name": "H_w_Y", "normalization_denominator": float("nan"),
            "normalized_statistic_name": "Q", "normalized_statistic": float("nan"),
            "sum_spatial_weights": 0.0, "zero_neighbor_denominator_residents": zero_residents,
            "boundary_case": "all_spatial_autocorrelation_weights_zero",
        }
    else:
        joint = joint_mass / mass_total
        px, py = joint.sum(axis=1), joint.sum(axis=0)
        h_x, h_y, h_xy = _entropy(px), _entropy(py), _entropy(joint.ravel())
        iw = h_x + h_y - h_xy
        if abs(iw) < 1e-14:
            iw = 0.0
        q = iw / h_y if h_y > 0 else float("nan")
        swmi = {
            "method": "SWMI_Zhang2026", "raw_statistic_name": "I_w", "raw_statistic": iw,
            "H_w_X": h_x, "H_w_Y": h_y, "H_w_XY": h_xy,
            "H_w_Y_given_X": h_xy - h_x,
            "normalization_denominator_name": "H_w_Y", "normalization_denominator": h_y,
            "normalized_statistic_name": "Q", "normalized_statistic": q,
            "sum_spatial_weights": mass_total, "zero_neighbor_denominator_residents": zero_residents,
            "boundary_case": None if h_y > 0 else "zero_weighted_target_entropy_ratio_undefined",
        }
    return srs, gamma, swmi


def spatial_baselines_resident_block_exact(
    block_counts: np.ndarray,
    stratum_codes: np.ndarray,
    adjacency,
) -> tuple[dict[str, float | int | str | None], np.ndarray, dict[str, float | int | str | None]]:
    """Compute SRS-GD and SWMI together while sharing neighborhood aggregation."""
    codes = np.asarray(stratum_codes, dtype=np.int64)
    counts, populations, local_positive, same_joint_neighbors, neighbor_denominator = (
        _resident_spatial_components(block_counts, codes, adjacency)
    )
    return spatial_baselines_from_components(
        counts,
        codes,
        populations,
        local_positive,
        same_joint_neighbors,
        neighbor_denominator,
    )


def srs_full_population_t_test(
    gamma_by_block: np.ndarray,
    block_populations: np.ndarray,
) -> dict[str, float | int | str]:
    """Analytic one-sided one-sample t test described for SRS_F.

    This uses all residents (with block-level repeated gamma) because the paper does
    not specify the size of its suggested 'small fraction'. The requested 10,000-run
    conditional permutation is reported separately and is the primary common test.
    """
    from scipy.stats import t as student_t

    gamma = np.asarray(gamma_by_block, dtype=float)
    weights = np.asarray(block_populations, dtype=np.int64)
    n = int(weights.sum())
    mean = float(np.dot(weights, gamma) / n)
    if n <= 1:
        return {"srs_t": float("nan"), "srs_t_df": n - 1, "srs_t_p_one_sided": float("nan")}
    ss = float(np.dot(weights, np.square(gamma - mean)))
    variance = ss / (n - 1)
    if variance == 0.0:
        statistic = float("inf") if mean > 0 else 0.0
        p_value = 0.0 if mean > 0 else 1.0
    else:
        statistic = mean / np.sqrt(variance / n)
        p_value = float(student_t.sf(statistic, df=n - 1))
    return {"srs_t": statistic, "srs_t_df": n - 1, "srs_t_p_one_sided": p_value}
