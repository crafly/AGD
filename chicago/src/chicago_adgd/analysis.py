from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import RunConfig, ensure_directories
from .metrics import METRIC_NAMES, calculate_all
from .resampling import encode_partition, paired_observation_bootstrap, permutation_test


STRATIFICATIONS = ("community_area", "chicago_side", "ward", "police_district")


def _count_table(frame: pd.DataFrame, label: str, categories: list[str]) -> pd.DataFrame:
    missing = frame[label].isna()
    if (frame.loc[missing, categories].sum(axis=1) > 0).any():
        raise ValueError(f"Populated records have missing labels in {label}")
    eligible = frame.loc[~missing]
    grouped = eligible.groupby(label, observed=True)[categories].sum().sort_index()
    grouped.index = grouped.index.astype(str)
    return grouped


def _expected_labels(cfg: RunConfig, blocks: pd.DataFrame, label: str) -> list[str]:
    if label == "community_area":
        return [f"{value:02d}" for value in range(1, 78)]
    if label == "ward":
        return [f"{value:02d}" for value in range(1, 51)]
    if label == "police_district":
        return sorted(blocks[label].dropna().astype(str).unique().tolist())
    if label == "chicago_side":
        return sorted(blocks[label].dropna().astype(str).unique().tolist())
    raise ValueError(label)


def _layer_table_with_audit(
    cfg: RunConfig,
    blocks: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    categories = cfg.categories
    table = _count_table(blocks, label, categories)
    expected_labels = _expected_labels(cfg, blocks, label)
    table = table.reindex(expected_labels, fill_value=0)
    table.insert(0, "layer", table.index)
    table.insert(0, "stratification", label)
    table["total_pop"] = table[categories].sum(axis=1)
    table["zero_population_layer"] = table["total_pop"].eq(0)
    expected_count = int(cfg.values["project"]["expected_layers"][label])
    if len(table) != expected_count:
        raise ValueError(f"{label}: expected {expected_count} layers, got {len(table)}")
    city_total = int(blocks["total_pop"].sum())
    if not np.isclose(table["total_pop"].sum(), city_total):
        raise ValueError(f"{label}: layer populations do not conserve city total")
    return table.reset_index(drop=True)


def _metrics_rows(name: str, table: pd.DataFrame, categories: list[str], tie_policy: str) -> list[dict]:
    metrics = calculate_all(table[categories].to_numpy(dtype=float), tie_policy)
    return [{"stratification": name, **result.to_dict()} for result in metrics.values()]


def _fractional_table(
    blocks: pd.DataFrame,
    crosswalk: pd.DataFrame,
    label: str,
    categories: list[str],
) -> pd.DataFrame:
    merged = crosswalk[["block_geoid", label, "source_frac"]].merge(
        blocks[["block_geoid", *categories]],
        on="block_geoid",
        how="inner",
        validate="many_to_one",
    )
    for category in categories:
        merged[category] = merged[category] * merged["source_frac"]
    return merged.groupby(label, observed=True)[categories].sum().sort_index()


def _boundary_sensitivity(cfg: RunConfig, blocks: pd.DataFrame) -> pd.DataFrame:
    processed = cfg.path("processed")
    categories = cfg.categories
    tie_policy = cfg.values["analysis"]["mode_tie_policy"]
    alternatives = pd.read_parquet(processed / "block_assignment_alternatives.parquet")
    frame = blocks.merge(alternatives, on="block_geoid", how="left", validate="one_to_one")
    side_map = pd.read_csv(
        cfg.root / "data" / "sides_mapping.csv",
        dtype={"community_area": str, "chicago_side": str},
    )
    side_map["community_area"] = side_map["community_area"].str.zfill(2)
    side_lookup = side_map.set_index("community_area")["chicago_side"]
    frame["chicago_side_point"] = frame["community_area_point"].map(side_lookup)
    frame["chicago_side_max_overlap"] = frame["community_area_max_overlap"].map(side_lookup)

    rows: list[dict] = []
    discrete = {
        "community_area": ["community_area_point", "community_area_max_overlap"],
        "chicago_side": ["chicago_side_point", "chicago_side_max_overlap"],
        "ward": ["ward_point", "ward_max_overlap"],
        "police_district": ["police_district_point", "police_district_max_overlap"],
    }
    for stratification, columns in discrete.items():
        for column in columns:
            eligible = frame[frame["total_pop"] > 0]
            if eligible[column].isna().any():
                continue
            table = _count_table(eligible, column, categories)
            assignment = "census_internal_point" if column.endswith("_point") else "maximum_area_overlap"
            for row in _metrics_rows(stratification, table, categories, tie_policy):
                row["assignment"] = assignment
                row["population_analyzed"] = float(table[categories].to_numpy().sum())
                rows.append(row)

    for stratification in STRATIFICATIONS:
        crosswalk = pd.read_parquet(processed / f"crosswalk_{stratification}_area.parquet")
        table = _fractional_table(blocks, crosswalk, stratification, categories)
        analyzed_population = float(table[categories].to_numpy().sum())
        expected_population = float(blocks[categories].to_numpy().sum())
        if not np.isclose(analyzed_population, expected_population, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"Fractional {stratification} sensitivity failed population conservation: "
                f"{analyzed_population} != {expected_population}"
            )
        for row in _metrics_rows(stratification, table, categories, tie_policy):
            row["assignment"] = "area_weighted_fractional"
            row["population_analyzed"] = analyzed_population
            rows.append(row)
    return pd.DataFrame(rows)


def _classify_interaction(joint: float, first: float, second: float, tolerance: float) -> str:
    minimum, maximum, total = min(first, second), max(first, second), first + second
    if joint < minimum - tolerance:
        return "NW"
    if np.isclose(joint, minimum, rtol=0.0, atol=tolerance) or np.isclose(
        joint, maximum, rtol=0.0, atol=tolerance
    ):
        return "SFE"
    if joint < maximum - tolerance:
        return "UW"
    if np.isclose(joint, total, rtol=0.0, atol=tolerance):
        return "IND"
    if joint < total - tolerance:
        return "BE"
    return "NE"


def _ci(values: np.ndarray, quantiles: tuple[float, float]) -> tuple[float, float]:
    low, high = np.quantile(values, quantiles)
    return float(low), float(high)


def _interaction_support(
    interaction_type: str,
    ci_min: tuple[float, float],
    ci_max: tuple[float, float],
    ci_sum: tuple[float, float],
    joint: float,
    minimum: float,
    maximum: float,
    total: float,
    tolerance: float,
) -> tuple[bool, str]:
    if interaction_type == "NW":
        return ci_min[1] < 0, "joint_minus_MIN CI must be entirely below 0"
    if interaction_type == "UW":
        return ci_min[0] > 0 and ci_max[1] < 0, "joint>MIN and joint<MAX must both be supported"
    if interaction_type == "BE":
        return ci_max[0] > 0 and ci_sum[1] < 0, "joint>MAX and joint<SUM must both be supported"
    if interaction_type == "NE":
        return ci_sum[0] > 0, "joint_minus_SUM CI must be entirely above 0"
    if interaction_type == "SFE":
        equal_to_min = np.isclose(joint, minimum, rtol=0.0, atol=tolerance)
        equal_to_max = np.isclose(joint, maximum, rtol=0.0, atol=tolerance)
        min_supported = equal_to_min and ci_min[0] <= 0.0 <= ci_min[1]
        max_supported = equal_to_max and ci_max[0] <= 0.0 <= ci_max[1]
        return bool(min_supported or max_supported), (
            "for the observed joint=MIN or joint=MAX equality, the corresponding "
            "bootstrap CI must contain 0"
        )
    if interaction_type == "IND":
        equal_to_sum = np.isclose(joint, total, rtol=0.0, atol=tolerance)
        return bool(equal_to_sum and ci_sum[0] <= 0.0 <= ci_sum[1]), (
            "for the observed joint=SUM equality, joint_minus_SUM CI must contain 0"
        )
    raise ValueError(interaction_type)


def _collapse_small_layers(table: pd.DataFrame, threshold: int, categories: list[str]) -> pd.DataFrame:
    populations = table[categories].sum(axis=1)
    small = populations < threshold
    pieces = [table.loc[~small, categories]]
    if small.any():
        pooled = table.loc[small, categories].sum(axis=0).to_frame().T
        pooled.index = [f"__POOLED_LT_{threshold}__"]
        pieces.append(pooled)
    return pd.concat(pieces, axis=0)


def _leave_one_layer_out(
    stratification: str,
    table: pd.DataFrame,
    categories: list[str],
    tie_policy: str,
) -> list[dict]:
    positive = table[table[categories].sum(axis=1) > 0]
    baseline = calculate_all(positive[categories].to_numpy(float), tie_policy)
    rows: list[dict] = []
    for layer in positive.index:
        reduced = positive.drop(index=layer)
        if reduced[categories].to_numpy().sum() <= 0:
            continue
        metrics = calculate_all(reduced[categories].to_numpy(float), tie_policy)
        for metric in METRIC_NAMES:
            rows.append(
                {
                    "stratification": stratification,
                    "omitted_layer": str(layer),
                    "metric": metric,
                    "baseline_ssh": baseline[metric].ssh,
                    "leave_one_out_ssh": metrics[metric].ssh,
                    "difference": metrics[metric].ssh - baseline[metric].ssh,
                }
            )
    return rows


def run_analysis(cfg: RunConfig) -> Path:
    ensure_directories(cfg)
    processed, results = cfg.path("processed"), cfg.path("results")
    blocks = pd.read_parquet(processed / "blocks_with_main_labels.parquet")
    categories = cfg.categories
    analysis_cfg = cfg.values["analysis"]
    tie_policy = analysis_cfg["mode_tie_policy"]
    alpha = float(analysis_cfg["alpha"])
    null_quantiles = tuple(float(value) for value in analysis_cfg["null_interval_percentiles"])
    bootstrap_quantiles = tuple(
        float(value) for value in analysis_cfg["bootstrap_interval_quantiles"]
    )

    layer_tables: dict[str, pd.DataFrame] = {}
    fd_rows: list[dict] = []
    leave_one_rows: list[dict] = []
    seed_offsets = {name: index * 1000 for index, name in enumerate(STRATIFICATIONS)}
    for stratification in STRATIFICATIONS:
        layer_export = _layer_table_with_audit(cfg, blocks, stratification)
        layer_export.to_csv(results / f"layer_counts_{stratification}.csv", index=False)
        table = layer_export.set_index("layer")[categories]
        layer_tables[stratification] = table
        permutation_rows = permutation_test(
            table.to_numpy(),
            repetitions=int(analysis_cfg["permutation_repetitions"]),
            seed=int(analysis_cfg["permutation_seed"]) + seed_offsets[stratification],
            null_interval_percentiles=null_quantiles,
            mode_tie_policy=tie_policy,
        )
        for row in permutation_rows:
            row["stratification"] = stratification
            row["alpha"] = alpha
            row["significant_primary"] = row["p_value_ge_primary"] < alpha
            fd_rows.append(row)
        leave_one_rows.extend(_leave_one_layer_out(stratification, table, categories, tie_policy))
    pd.DataFrame(fd_rows).to_csv(results / "fd_results.csv", index=False)
    pd.DataFrame(leave_one_rows).to_csv(results / "leave_one_layer_out.csv", index=False)
    _boundary_sensitivity(cfg, blocks).to_csv(results / "boundary_assignment_sensitivity.csv", index=False)

    positive_blocks = blocks[blocks["total_pop"] > 0].reset_index(drop=True)
    partitions = {
        name: encode_partition(name, positive_blocks[name].astype(str).to_numpy())
        for name in STRATIFICATIONS
    }
    id_pairs = [tuple(pair) for pair in analysis_cfg["id_pairs"]]
    joint_names: dict[tuple[str, str], str] = {}
    for first, second in id_pairs:
        name = f"{first}__X__{second}"
        joint_names[(first, second)] = name
        joint_label = positive_blocks[first].astype(str) + "||" + positive_blocks[second].astype(str)
        positive_blocks[name] = joint_label
        partitions[name] = encode_partition(name, joint_label.to_numpy())

    bootstrap = paired_observation_bootstrap(
        positive_blocks[categories].to_numpy(float),
        partitions,
        repetitions=int(analysis_cfg["bootstrap_repetitions"]),
        seed=int(analysis_cfg["bootstrap_seed"]),
        mode_tie_policy=tie_policy,
    )

    ed_rows: list[dict] = []
    observed = {
        name: calculate_all(
            _count_table(positive_blocks, name, categories).to_numpy(float), tie_policy
        )
        for name in STRATIFICATIONS
    }
    for first, second in itertools.combinations(STRATIFICATIONS, 2):
        for metric in METRIC_NAMES:
            difference = observed[first][metric].ssh - observed[second][metric].ssh
            distribution = bootstrap[first][metric] - bootstrap[second][metric]
            low, high = _ci(distribution, bootstrap_quantiles)
            ed_rows.append(
                {
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "directional_difference_first_minus_second": difference,
                    "first_raw_statistic_name": observed[first][metric].raw_statistic_name,
                    "first_raw_statistic": observed[first][metric].raw_statistic,
                    "second_raw_statistic_name": observed[second][metric].raw_statistic_name,
                    "second_raw_statistic": observed[second][metric].raw_statistic,
                    "raw_directional_difference_auxiliary": (
                        observed[first][metric].raw_statistic
                        - observed[second][metric].raw_statistic
                    ),
                    "ed_definition_scale": "normalized_SSH",
                    "ci_low": low,
                    "ci_high": high,
                    "significant_two_sided": low > 0 or high < 0,
                    "conclusion": (
                        f"{first} higher" if low > 0 else f"{second} higher" if high < 0 else "not statistically distinguished"
                    ),
                    "bootstrap_repetitions": int(analysis_cfg["bootstrap_repetitions"]),
                    "seed": int(analysis_cfg["bootstrap_seed"]),
                    "bootstrap_unit": analysis_cfg["bootstrap_unit"],
                    "bootstrap_interval_quantile_low": bootstrap_quantiles[0],
                    "bootstrap_interval_quantile_high": bootstrap_quantiles[1],
                }
            )
    pd.DataFrame(ed_rows).to_csv(results / "ed_results.csv", index=False)

    id_rows: list[dict] = []
    small_audit_rows: list[dict] = []
    small_sensitivity_rows: list[dict] = []
    tolerance = float(analysis_cfg["equality_tolerance"])
    for first, second in id_pairs:
        joint_name = joint_names[(first, second)]
        joint_table = _count_table(positive_blocks, joint_name, categories)
        joint_layers_possible = int(
            positive_blocks[first].nunique() * positive_blocks[second].nunique()
        )
        joint_empty_layers = joint_layers_possible - int(len(joint_table))
        joint_metrics = calculate_all(joint_table.to_numpy(float), tie_policy)
        population = joint_table[categories].sum(axis=1)
        for layer, value in population.items():
            small_audit_rows.append(
                {
                    "interaction": f"{first} x {second}",
                    "joint_layer": layer,
                    "population": float(value),
                    **{
                        f"below_{threshold}": bool(value < int(threshold))
                        for threshold in analysis_cfg["small_joint_population_thresholds"]
                    },
                }
            )
        for threshold in analysis_cfg["small_joint_population_thresholds"]:
            collapsed = _collapse_small_layers(joint_table, int(threshold), categories)
            collapsed_metrics = calculate_all(collapsed.to_numpy(float), tie_policy)
            for metric in METRIC_NAMES:
                small_sensitivity_rows.append(
                    {
                        "interaction": f"{first} x {second}",
                        "threshold": int(threshold),
                        "operation": "pool_all_joint_layers_below_threshold_population_preserved",
                        "metric": metric,
                        "ssh": collapsed_metrics[metric].ssh,
                        "layers_after_pooling": int(len(collapsed)),
                    }
                )
        for metric in METRIC_NAMES:
            first_value = observed[first][metric].ssh
            second_value = observed[second][metric].ssh
            joint_value = joint_metrics[metric].ssh
            minimum, maximum, total = min(first_value, second_value), max(first_value, second_value), first_value + second_value
            interaction_type = _classify_interaction(joint_value, first_value, second_value, tolerance)
            joint_boot = bootstrap[joint_name][metric]
            min_boot = np.minimum(bootstrap[first][metric], bootstrap[second][metric])
            max_boot = np.maximum(bootstrap[first][metric], bootstrap[second][metric])
            sum_boot = bootstrap[first][metric] + bootstrap[second][metric]
            ci_min = _ci(joint_boot - min_boot, bootstrap_quantiles)
            ci_max = _ci(joint_boot - max_boot, bootstrap_quantiles)
            ci_sum = _ci(joint_boot - sum_boot, bootstrap_quantiles)
            supported, requirement = _interaction_support(
                interaction_type,
                ci_min,
                ci_max,
                ci_sum,
                joint_value,
                minimum,
                maximum,
                total,
                tolerance,
            )
            id_rows.append(
                {
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "first_ssh": first_value,
                    "second_ssh": second_value,
                    "joint_ssh": joint_value,
                    "raw_statistic_name": observed[first][metric].raw_statistic_name,
                    "first_raw_statistic": observed[first][metric].raw_statistic,
                    "second_raw_statistic": observed[second][metric].raw_statistic,
                    "joint_raw_statistic": joint_metrics[metric].raw_statistic,
                    "first_denominator_name": observed[first][metric].denominator_name,
                    "first_denominator": observed[first][metric].denominator,
                    "second_denominator_name": observed[second][metric].denominator_name,
                    "second_denominator": observed[second][metric].denominator,
                    "joint_denominator_name": joint_metrics[metric].denominator_name,
                    "joint_denominator": joint_metrics[metric].denominator,
                    "id_definition_scale": "normalized_SSH",
                    "MIN": minimum,
                    "MAX": maximum,
                    "SUM": total,
                    "interaction_type": interaction_type,
                    "joint_minus_MIN_ci_low": ci_min[0],
                    "joint_minus_MIN_ci_high": ci_min[1],
                    "joint_minus_MAX_ci_low": ci_max[0],
                    "joint_minus_MAX_ci_high": ci_max[1],
                    "joint_minus_SUM_ci_low": ci_sum[0],
                    "joint_minus_SUM_ci_high": ci_sum[1],
                    "type_statistically_supported": supported,
                    "support_requirement": requirement,
                    "joint_layers_observed": int(len(joint_table)),
                    "joint_layers_possible_cartesian": joint_layers_possible,
                    "joint_empty_layers_cartesian": joint_empty_layers,
                    "joint_minimum_layer_population": float(population.min()),
                    "bootstrap_repetitions": int(analysis_cfg["bootstrap_repetitions"]),
                    "seed": int(analysis_cfg["bootstrap_seed"]),
                    "bootstrap_unit": analysis_cfg["bootstrap_unit"],
                    "bootstrap_interval_quantile_low": bootstrap_quantiles[0],
                    "bootstrap_interval_quantile_high": bootstrap_quantiles[1],
                }
            )
    pd.DataFrame(id_rows).to_csv(results / "id_results.csv", index=False)
    pd.DataFrame(small_audit_rows).to_csv(results / "id_joint_layer_audit.csv", index=False)
    pd.DataFrame(small_sensitivity_rows).to_csv(results / "id_small_layer_sensitivity.csv", index=False)

    run_audit = {
        "full_census_population": int(blocks["total_pop"].sum()),
        "positive_population_blocks_used_to_compress_resident_observations": int(len(positive_blocks)),
        "zero_population_blocks_with_no_resident_observations": int(blocks["total_pop"].eq(0).sum()),
        "permutation_repetitions": int(analysis_cfg["permutation_repetitions"]),
        "bootstrap_repetitions": int(analysis_cfg["bootstrap_repetitions"]),
        "permutation_primary_tail": "greater than or equal to observed, final paper Section III-E",
        "permutation_tail_sensitivity": "strictly greater than observed",
        "bootstrap_unit": analysis_cfg["bootstrap_unit"],
        "bootstrap_interval_quantiles": list(bootstrap_quantiles),
        "bootstrap_interpretation": (
            "Paired ordinary bootstrap of resident observations, implemented exactly from aggregated "
            "block-category counts. It follows the final paper but ignores spatial dependence and is not "
            "causal evidence."
        ),
    }
    (results / "analysis_run_audit.json").write_text(
        json.dumps(run_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Run the baseline FD suite after the complete AD-GD FD/ED/ID workflow.
    # The local import avoids a cycle because baseline_analysis reuses helpers here.
    from .baseline_analysis import run_baseline_analysis

    run_baseline_analysis(cfg)
    return results / "fd_results.csv"
