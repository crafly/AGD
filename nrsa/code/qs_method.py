from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class SpatialMatrices:
    weights: np.ndarray
    weighted_semisquared_difference: np.ndarray
    distance_floor_km: float
    zero_distance_pair_count: int
    minimum_positive_distance_km: float
    maximum_distance_km: float
    beta: float


def great_circle_distance_matrix(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Return the symmetric great-circle distance matrix in kilometres."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    if lat.ndim != 1 or lon.ndim != 1 or lat.shape != lon.shape:
        raise ValueError("Latitude and longitude must be same-length one-dimensional arrays.")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Coordinates must be finite.")
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    distance = EARTH_RADIUS_KM * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    np.fill_diagonal(distance, 0.0)
    return distance


def build_spatial_matrices(
    y: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    beta: float = 1.0,
    distance_floor_km: float | None = None,
) -> SpatialMatrices:
    """Build w_ij=d_ij^-beta and w_ij*(y_i-y_j)^2/2 matrices.

    The paper does not define inverse distance for distinct observations sharing an
    identical coordinate. When such pairs occur, the default finite convention is
    to replace only their zero distance by the smallest positive inter-site distance
    in this dataset. The selected floor and pair count are returned for auditing.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("The dependent variable must be a finite one-dimensional array.")
    if beta <= 0 or not np.isfinite(beta):
        raise ValueError("beta must be finite and positive.")
    distance = great_circle_distance_matrix(lat_deg, lon_deg)
    if distance.shape != (len(y), len(y)):
        raise ValueError("Coordinate and target lengths differ.")

    upper = np.triu_indices(len(y), 1)
    upper_distance = distance[upper]
    positive = upper_distance[upper_distance > 1e-12]
    if len(positive) == 0:
        raise ValueError("No positive inter-site distance is available.")
    minimum_positive = float(np.min(positive))
    zero_pair_count = int(np.count_nonzero(upper_distance <= 1e-12))
    floor = minimum_positive if distance_floor_km is None else float(distance_floor_km)
    if floor <= 0 or not np.isfinite(floor):
        raise ValueError("distance_floor_km must be finite and positive.")

    off_diagonal = ~np.eye(len(y), dtype=bool)
    zero_off_diagonal = off_diagonal & (distance <= 1e-12)
    distance[zero_off_diagonal] = floor
    weights = np.zeros_like(distance)
    weights[off_diagonal] = distance[off_diagonal] ** (-beta)
    dy = y[:, None] - y[None, :]
    weighted_cross = weights * (dy * dy / 2.0)
    return SpatialMatrices(
        weights=np.ascontiguousarray(weights),
        weighted_semisquared_difference=np.ascontiguousarray(weighted_cross),
        distance_floor_km=floor,
        zero_distance_pair_count=zero_pair_count,
        minimum_positive_distance_km=minimum_positive,
        maximum_distance_km=float(np.max(upper_distance)),
        beta=float(beta),
    )


def weighted_spatial_variance(
    indices: np.ndarray,
    weights: np.ndarray,
    weighted_cross: np.ndarray,
) -> tuple[float, float, float]:
    """Equation (5)-(6), using each unordered pair once (ratio unchanged)."""
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) < 2:
        raise ValueError("Every stratum must contain at least two sites for q_s.")
    block_w = weights[np.ix_(indices, indices)]
    block_cross = weighted_cross[np.ix_(indices, indices)]
    denominator = float(np.triu(block_w, 1).sum(dtype=np.float64))
    numerator = float(np.triu(block_cross, 1).sum(dtype=np.float64))
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("The within-stratum spatial weight sum is invalid.")
    return numerator / denominator, numerator, denominator


def observed_qs(
    labels: np.ndarray,
    weights: np.ndarray,
    weighted_cross: np.ndarray,
) -> tuple[float, float, list[dict[str, float | int | str]]]:
    """Compute PSD q_s from equations (8)-(9) for a categorical factor."""
    labels = np.asarray(labels).astype(str)
    n = len(labels)
    if weights.shape != (n, n) or weighted_cross.shape != (n, n):
        raise ValueError("Matrix dimensions do not match labels.")
    all_indices = np.arange(n, dtype=np.int64)
    gamma_total, total_numerator, total_denominator = weighted_spatial_variance(
        all_indices, weights, weighted_cross
    )
    if gamma_total <= 0 or not np.isfinite(gamma_total):
        raise ValueError("The global spatial variance must be finite and positive.")
    components: list[dict[str, float | int | str]] = []
    weighted_within = 0.0
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        gamma_h, numerator_h, denominator_h = weighted_spatial_variance(indices, weights, weighted_cross)
        weighted_within += len(indices) * gamma_h
        components.append({
            "stratum": str(label),
            "n": int(len(indices)),
            "gamma_h": float(gamma_h),
            "weighted_n_gamma_h": float(len(indices) * gamma_h),
            "within_weighted_semisquared_sum": float(numerator_h),
            "within_weight_sum": float(denominator_h),
        })
    qs = 1.0 - weighted_within / (n * gamma_total)
    for row in components:
        row["gamma_total"] = float(gamma_total)
        row["total_weighted_semisquared_sum"] = float(total_numerator)
        row["total_weight_sum"] = float(total_denominator)
        row["qs"] = float(qs)
    return float(qs), float(gamma_total), components


@njit(cache=True, parallel=True)
def _qs_from_random_orders(
    random_orders: np.ndarray,
    group_sizes: np.ndarray,
    weights: np.ndarray,
    weighted_cross: np.ndarray,
    gamma_total: float,
) -> np.ndarray:
    """Evaluate many fixed-count label permutations without changing the formula."""
    permutations = random_orders.shape[0]
    n = random_orders.shape[1]
    result = np.empty(permutations, dtype=np.float64)
    for b in prange(permutations):
        weighted_within = 0.0
        start = 0
        for group_index in range(len(group_sizes)):
            size = int(group_sizes[group_index])
            stop = start + size
            numerator = 0.0
            denominator = 0.0
            for left in range(start, stop - 1):
                i = int(random_orders[b, left])
                for right in range(left + 1, stop):
                    j = int(random_orders[b, right])
                    numerator += weighted_cross[i, j]
                    denominator += weights[i, j]
            if denominator <= 0.0:
                weighted_within = np.nan
                break
            weighted_within += size * (numerator / denominator)
            start = stop
        result[b] = 1.0 - weighted_within / (n * gamma_total)
    return result


def permutation_qs(
    group_sizes: np.ndarray,
    weights: np.ndarray,
    weighted_cross: np.ndarray,
    gamma_total: float,
    permutations: int,
    seed: int,
    chunk_size: int = 100,
    progress_label: str = "q_s",
) -> np.ndarray:
    """Run fixed-count label permutations in reproducible chunks."""
    group_sizes = np.asarray(group_sizes, dtype=np.int64)
    if permutations < 1:
        raise ValueError("permutations must be at least 1.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    n = int(group_sizes.sum())
    if np.any(group_sizes < 2):
        raise ValueError("Every permuted stratum must contain at least two sites.")
    rng = np.random.default_rng(seed)
    distribution = np.empty(permutations, dtype=np.float64)
    completed = 0
    while completed < permutations:
        current = min(chunk_size, permutations - completed)
        orders = np.empty((current, n), dtype=np.int32)
        for row in range(current):
            orders[row] = rng.permutation(n)
        distribution[completed:completed + current] = _qs_from_random_orders(
            orders, group_sizes, weights, weighted_cross, gamma_total
        )
        completed += current
        print(f"[{progress_label}] {completed:,}/{permutations:,} permutations", flush=True)
    if not np.isfinite(distribution).all():
        raise FloatingPointError("A non-finite permuted q_s value was produced.")
    return distribution

