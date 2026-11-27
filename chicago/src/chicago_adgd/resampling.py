from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .metrics import METRIC_NAMES, calculate_all


@dataclass(frozen=True)
class EncodedPartition:
    name: str
    labels: tuple[str, ...]
    codes: np.ndarray


def random_fixed_margin_table(
    row_totals: np.ndarray,
    column_totals: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    rows = np.asarray(row_totals, dtype=np.int64)
    remaining = np.asarray(column_totals, dtype=np.int64).copy()
    if (rows < 0).any() or (remaining < 0).any() or rows.sum() != remaining.sum():
        raise ValueError("Invalid margins")
    table = np.zeros((len(rows), len(remaining)), dtype=np.int64)
    for index, size in enumerate(rows[:-1]):
        table[index] = rng.multivariate_hypergeometric(remaining, int(size))
        remaining -= table[index]
    table[-1] = remaining
    if not np.array_equal(table.sum(axis=1), rows) or not np.array_equal(
        table.sum(axis=0), column_totals
    ):
        raise RuntimeError("Fixed-margin permutation generator violated a margin")
    return table


def permutation_test(
    counts: np.ndarray,
    repetitions: int,
    seed: int,
    null_interval_percentiles: tuple[float, float],
    mode_tie_policy: str,
) -> list[dict[str, object]]:
    integer_counts = np.asarray(counts)
    if not np.allclose(integer_counts, np.rint(integer_counts)):
        raise ValueError("Permutation test requires integer person counts")
    integer_counts = np.rint(integer_counts).astype(np.int64)
    integer_counts = integer_counts[integer_counts.sum(axis=1) > 0]
    row_totals = integer_counts.sum(axis=1)
    column_totals = integer_counts.sum(axis=0)
    observed = calculate_all(integer_counts, mode_tie_policy)
    null = {metric: np.empty(repetitions, dtype=float) for metric in METRIC_NAMES}
    rng = np.random.default_rng(seed)
    for iteration in range(repetitions):
        simulated = random_fixed_margin_table(row_totals, column_totals, rng)
        values = calculate_all(simulated, mode_tie_policy)
        for metric in METRIC_NAMES:
            null[metric][iteration] = values[metric].ssh
    output = []
    low_q, high_q = null_interval_percentiles
    for metric in METRIC_NAMES:
        obs = observed[metric]
        distribution = null[metric]
        strict_count = int(np.count_nonzero(distribution > obs.ssh))
        ge_count = int(np.count_nonzero(distribution >= obs.ssh))
        output.append(
            {
                **obs.to_dict(),
                "permutation_repetitions": repetitions,
                "seed": seed,
                "null_interval_low": float(np.quantile(distribution, low_q)),
                "null_interval_high": float(np.quantile(distribution, high_q)),
                "null_mean": float(distribution.mean()),
                "p_value_ge_primary": (ge_count + 1) / (repetitions + 1),
                "p_value_strict_gt_sensitivity": (strict_count + 1) / (repetitions + 1),
            }
        )
    return output


def encode_partition(name: str, labels: np.ndarray) -> EncodedPartition:
    text = np.asarray(labels, dtype=str)
    unique, codes = np.unique(text, return_inverse=True)
    return EncodedPartition(name, tuple(unique.tolist()), codes.astype(np.int64, copy=False))


def partition_counts(
    partition: EncodedPartition,
    block_category_counts: np.ndarray,
    multiplicities: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(block_category_counts, dtype=float)
    if multiplicities is not None:
        values = values * np.asarray(multiplicities, dtype=float)[:, None]
    output = np.empty((len(partition.labels), values.shape[1]), dtype=float)
    for category in range(values.shape[1]):
        output[:, category] = np.bincount(
            partition.codes,
            weights=values[:, category],
            minlength=len(partition.labels),
        )
    return output


def random_observation_bootstrap_counts(
    counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one ordinary observation bootstrap from an aggregated count table.

    This is exactly equivalent to expanding the integer counts into individual
    residents, drawing ``N`` residents with replacement, and aggregating them
    back to the same cells.
    """
    integer_counts = np.asarray(counts)
    if integer_counts.ndim != 2 or not np.allclose(integer_counts, np.rint(integer_counts)):
        raise ValueError("Observation bootstrap requires a two-dimensional integer count table")
    integer_counts = np.rint(integer_counts).astype(np.int64)
    if (integer_counts < 0).any() or integer_counts.sum() <= 0:
        raise ValueError("Observation bootstrap counts must be nonnegative and nonempty")
    total = int(integer_counts.sum())
    probabilities = integer_counts.ravel().astype(float) / total
    return rng.multinomial(total, probabilities).reshape(integer_counts.shape)


def paired_observation_bootstrap(
    block_category_counts: np.ndarray,
    partitions: Mapping[str, EncodedPartition],
    repetitions: int,
    seed: int,
    mode_tie_policy: str,
) -> dict[str, dict[str, np.ndarray]]:
    counts = np.asarray(block_category_counts)
    n_blocks = counts.shape[0]
    if counts.ndim != 2 or n_blocks == 0:
        raise ValueError("Bootstrap input must be a nonempty block-by-category table")
    if not np.allclose(counts, np.rint(counts)):
        raise ValueError("Observation bootstrap requires integer resident counts")
    counts = np.rint(counts).astype(np.int64)
    if (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("Bootstrap input must contain nonnegative resident counts")
    result = {
        name: {metric: np.empty(repetitions, dtype=float) for metric in METRIC_NAMES}
        for name in partitions
    }
    partition_names = list(partitions)
    if not partition_names:
        raise ValueError("At least one partition is required")
    if any(len(partitions[name].codes) != n_blocks for name in partition_names):
        raise ValueError("Every partition must have one label code per input block")
    code_matrix = np.column_stack([partitions[name].codes for name in partition_names])
    _, first_block_for_atom, block_to_atom = np.unique(
        code_matrix, axis=0, return_index=True, return_inverse=True
    )
    n_atoms = int(block_to_atom.max()) + 1
    atom_partition_codes = {
        name: partitions[name].codes[first_block_for_atom] for name in partition_names
    }
    atom_counts = np.empty((n_atoms, counts.shape[1]), dtype=np.int64)
    for category in range(counts.shape[1]):
        atom_counts[:, category] = np.bincount(
            block_to_atom,
            weights=counts[:, category],
            minlength=n_atoms,
        ).astype(np.int64)
    rng = np.random.default_rng(seed)
    for iteration in range(repetitions):
        sampled_atom_counts = random_observation_bootstrap_counts(atom_counts, rng)
        for name, partition in partitions.items():
            atom_codes = atom_partition_codes[name]
            table = np.empty((len(partition.labels), counts.shape[1]), dtype=float)
            for category in range(counts.shape[1]):
                table[:, category] = np.bincount(
                    atom_codes,
                    weights=sampled_atom_counts[:, category],
                    minlength=len(partition.labels),
                )
            metrics = calculate_all(table, mode_tie_policy)
            for metric in METRIC_NAMES:
                result[name][metric][iteration] = metrics[metric].ssh
    return result
