from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import random_table

from .analysis import STRATIFICATIONS, _count_table
from .baselines import (
    information_consistency_nominal,
    srs_full_population_t_test,
    unit_explanatory_power_nominal,
)
from .config import RunConfig
from .resampling import encode_partition, random_fixed_margin_table
from .spatial_neighbors import adjacency_within_order, build_first_order_block_adjacency
from .spatial_fast import spatial_baselines_resident_block_fast


def _interval(values: np.ndarray, quantiles: tuple[float, float]) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(finite, quantiles)
    return float(low), float(high)


def _significance(
    observed: float,
    null_normalized: np.ndarray,
    null_raw: np.ndarray,
    repetitions: int,
    seed: int,
    quantiles: tuple[float, float],
) -> dict[str, float | int]:
    paired_finite = np.isfinite(null_normalized) & np.isfinite(null_raw)
    valid_normalized = null_normalized[paired_finite]
    valid_raw = null_raw[paired_finite]
    valid_count = int(paired_finite.sum())
    norm_low, norm_high = _interval(valid_normalized, quantiles)
    raw_low, raw_high = _interval(valid_raw, quantiles)
    strict = int(np.count_nonzero(valid_normalized > observed))
    greater_equal = int(np.count_nonzero(valid_normalized >= observed))
    if valid_count == 0 or not np.isfinite(observed):
        p_strict = p_ge = float("nan")
        null_mean = float("nan")
    else:
        p_strict = (strict + 1) / (valid_count + 1)
        p_ge = (greater_equal + 1) / (valid_count + 1)
        null_mean = float(valid_normalized.mean())
    return {
        "null_raw_interval_low": raw_low,
        "null_raw_interval_high": raw_high,
        "null_normalized_interval_low": norm_low,
        "null_normalized_interval_high": norm_high,
        "null_normalized_mean": null_mean,
        "p_value_ge_primary": p_ge,
        "p_value_strict_gt_sensitivity": p_strict,
        "permutation_repetitions": repetitions,
        "permutation_primary_tail": "greater than or equal to observed",
        "permutation_tail_sensitivity": "strictly greater than observed",
        "valid_null_repetitions": valid_count,
        "undefined_null_repetitions": repetitions - valid_count,
        "seed": seed,
    }


def _nonspatial_baselines(
    cfg: RunConfig,
    blocks: pd.DataFrame,
) -> list[dict[str, object]]:
    analysis = cfg.values["analysis"]
    repetitions = int(analysis["permutation_repetitions"])
    base_seed = int(analysis["baseline_permutation_seed"])
    quantiles = tuple(float(x) for x in analysis["null_interval_percentiles"])
    categories = cfg.categories
    rows: list[dict[str, object]] = []
    for offset, name in enumerate(STRATIFICATIONS):
        table = _count_table(blocks, name, categories).to_numpy(np.int64)
        observed_ic = information_consistency_nominal(table)
        observed_bn = unit_explanatory_power_nominal(table)
        null_i = np.empty(repetitions, dtype=float)
        null_in = np.empty(repetitions, dtype=float)
        null_bn = np.empty(repetitions, dtype=float)
        rng = np.random.default_rng(base_seed + offset * 1000)
        row_totals = table.sum(axis=1)
        column_totals = table.sum(axis=0)
        for iteration in range(repetitions):
            simulated = random_fixed_margin_table(row_totals, column_totals, rng)
            ic = information_consistency_nominal(simulated)
            bn = unit_explanatory_power_nominal(simulated)
            null_i[iteration] = float(ic["raw_statistic"])
            null_in[iteration] = float(ic["normalized_statistic"])
            null_bn[iteration] = float(bn["normalized_statistic"])
        seed = base_seed + offset * 1000
        ic_sig = _significance(
            float(observed_ic["normalized_statistic"]), null_in, null_i,
            repetitions, seed, quantiles,
        )
        bn_sig = _significance(
            float(observed_bn["normalized_statistic"]), null_bn, null_in,
            repetitions, seed, quantiles,
        )
        rows.append({"stratification": name, **observed_ic, **ic_sig})
        # The paper defines B_N significance by its corresponding R_N result.
        rows.append(
            {
                "stratification": name,
                **observed_bn,
                **bn_sig,
                "significance_inherited_from": "R_N permutation test, Bai 2026 Section IV-B",
            }
        )
    return rows


def _spatial_null_distributions(
    block_counts: np.ndarray,
    partitions: dict[str, np.ndarray],
    adjacency,
    repetitions: int,
    seed: int,
    checkpoint: Path,
    checkpoint_every: int,
) -> dict[str, dict[str, np.ndarray]]:
    metric_names = ("srs_D", "swmi_Iw", "swmi_Q")
    null = {
        name: {metric: np.full(repetitions, np.nan, dtype=float) for metric in metric_names}
        for name in partitions
    }
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(block_counts).view(np.uint8))
    digest.update(np.ascontiguousarray(adjacency.indptr).view(np.uint8))
    digest.update(np.ascontiguousarray(adjacency.indices).view(np.uint8))
    for name in sorted(partitions):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(partitions[name]).view(np.uint8))
    fingerprint = digest.hexdigest()
    start = 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as loaded:
            if (
                int(loaded["repetitions"]) == repetitions
                and int(loaded["seed"]) == seed
                and str(loaded["fingerprint"]) == fingerprint
            ):
                start = int(loaded["completed"])
                for name in partitions:
                    for metric in metric_names:
                        null[name][metric][:start] = loaded[f"{name}__{metric}"][:start]
    row_totals = block_counts.sum(axis=1).astype(np.int64)
    column_totals = block_counts.sum(axis=0).astype(np.int64)
    for iteration in range(start, repetitions):
        # Per-iteration SeedSequence makes checkpoints exactly resumable.
        rng = np.random.default_rng(np.random.SeedSequence([seed, iteration]))
        simulated = random_table.rvs(
            row_totals,
            column_totals,
            method="patefield",
            random_state=rng,
        ).astype(np.int64, copy=False)
        for name, codes in partitions.items():
            srs, _, swmi = spatial_baselines_resident_block_fast(simulated, codes, adjacency)
            null[name]["srs_D"][iteration] = float(srs["D"])
            null[name]["swmi_Iw"][iteration] = float(swmi["raw_statistic"])
            null[name]["swmi_Q"][iteration] = float(swmi["normalized_statistic"])
        completed = iteration + 1
        if completed % checkpoint_every == 0 or completed == repetitions:
            payload: dict[str, object] = {
                "completed": completed,
                "repetitions": repetitions,
                "seed": seed,
                "fingerprint": fingerprint,
            }
            for name in partitions:
                for metric in metric_names:
                    payload[f"{name}__{metric}"] = null[name][metric]
            temporary_checkpoint = checkpoint.with_name(checkpoint.name + ".tmp.npz")
            np.savez_compressed(temporary_checkpoint, **payload)
            temporary_checkpoint.replace(checkpoint)
            print(f"spatial baseline permutations: {completed}/{repetitions}", flush=True)
    return null


def run_baseline_analysis(cfg: RunConfig) -> Path:
    processed, results = cfg.path("processed"), cfg.path("results")
    blocks_all = pd.read_parquet(processed / "blocks_with_main_labels.parquet")
    nonspatial_rows = _nonspatial_baselines(cfg, blocks_all)

    adjacency_path = build_first_order_block_adjacency(cfg, blocks_all)
    order1_all = sparse.load_npz(adjacency_path)
    positive_mask = blocks_all["total_pop"].to_numpy() > 0
    blocks = blocks_all.loc[positive_mask].reset_index(drop=True)
    categories = cfg.categories
    counts = blocks[categories].to_numpy(np.int64)
    main_order = int(cfg.values["baseline"]["main_neighborhood_order"])
    orders = [int(value) for value in cfg.values["baseline"]["sensitivity_neighborhood_orders"]]
    if main_order not in orders:
        orders.insert(0, main_order)
    partitions = {
        name: encode_partition(name, blocks[name].astype(str).to_numpy()).codes
        for name in STRATIFICATIONS
    }
    observed_main: dict[str, tuple[dict, dict, np.ndarray]] = {}
    sensitivity_rows: list[dict[str, object]] = []
    for order in orders:
        adjacency_all = adjacency_within_order(order1_all, order)
        adjacency = adjacency_all[positive_mask][:, positive_mask].tocsr()
        for name, codes in partitions.items():
            srs, gamma, swmi = spatial_baselines_resident_block_fast(counts, codes, adjacency)
            sensitivity_rows.append(
                {"stratification": name, "neighborhood_order": order, **srs}
            )
            sensitivity_rows.append(
                {"stratification": name, "neighborhood_order": order, **swmi}
            )
            if order == main_order:
                observed_main[name] = (srs, swmi, gamma)
    pd.DataFrame(sensitivity_rows).to_csv(
        results / "baseline_spatial_neighborhood_sensitivity.csv", index=False
    )

    main_adjacency = adjacency_within_order(order1_all, main_order)
    main_adjacency = main_adjacency[positive_mask][:, positive_mask].tocsr()
    analysis = cfg.values["analysis"]
    repetitions = int(analysis["permutation_repetitions"])
    spatial_seed = int(analysis["spatial_baseline_permutation_seed"])
    checkpoint = results / ".baseline_spatial_null_checkpoint.npz"
    null = _spatial_null_distributions(
        counts,
        partitions,
        main_adjacency,
        repetitions,
        spatial_seed,
        checkpoint,
        int(cfg.values["baseline"]["checkpoint_every"]),
    )
    quantiles = tuple(float(x) for x in analysis["null_interval_percentiles"])
    alpha = float(analysis["alpha"])
    spatial_rows: list[dict[str, object]] = []
    populations = counts.sum(axis=1)
    for name in STRATIFICATIONS:
        srs, swmi, gamma = observed_main[name]
        srs_sig = _significance(
            float(srs["D"]), null[name]["srs_D"], null[name]["srs_D"],
            repetitions, spatial_seed, quantiles,
        )
        srs_t = srs_full_population_t_test(gamma, populations)
        spatial_rows.append(
            {
                "stratification": name,
                "neighborhood_order": main_order,
                **srs,
                **srs_sig,
                **srs_t,
                "primary_significance_test": f"{repetitions} fixed-margin conditional permutations",
            }
        )
        swmi_sig = _significance(
            float(swmi["normalized_statistic"]),
            null[name]["swmi_Q"],
            null[name]["swmi_Iw"],
            repetitions,
            spatial_seed,
            quantiles,
        )
        spatial_rows.append(
            {
                "stratification": name,
                "neighborhood_order": main_order,
                **swmi,
                **swmi_sig,
                "primary_significance_test": (
                    f"{repetitions} fixed-margin conditional permutations; SWMI paper defines no p-value"
                ),
            }
        )
    combined = pd.DataFrame(nonspatial_rows + spatial_rows)
    combined["alpha"] = alpha
    combined["significant_primary"] = combined["p_value_ge_primary"] < alpha
    path = results / "baseline_fd_results.csv"
    combined.to_csv(path, index=False)
    audit = {
        "methods": [
            "Bai2023 information consistency I_N",
            "Bai2026 nominal unit explanatory power B_N",
            "Bai2022 SRS-GD factor detector (D, SE)",
            "Zhang2026 SWMI (I_w, Q)",
        ],
        "spatial_observation_extension": (
            "Each resident remains an observation. Census-block adjacency induces resident neighborhoods; "
            "block-category counts are an exact aggregation, and block modal categories are never substituted."
        ),
        "main_neighborhood_order": main_order,
        "sensitivity_neighborhood_orders": orders,
        "permutation_repetitions": repetitions,
        "conditional_null": (
            "Block populations and citywide five-category totals fixed; resident categories randomized across blocks."
        ),
        "srs_significance_note": (
            "The paper's one-sided Student t test is included as an auxiliary full-population analytic result. "
            f"The common {repetitions:,}-run conditional permutation is primary because the paper does not specify sample size."
        ),
        "swmi_significance_note": (
            "The SWMI paper defines no significance test; the same conditional permutation design is added explicitly."
        ),
    }
    (results / "baseline_run_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path
