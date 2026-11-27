"""Run the published EPA NRSA analysis with the retained experiment code."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT.parent / "natural_earth"))

import numba
import numpy as np
import pandas as pd

from alternative_stratification_analysis import load_extended_data
from common import TABLE_DIR, ensure_dirs
from detector_analysis import run_analysis
from download_data import main as download
from permutation_test import RANDOM_SEED, run_scale
from prepare_nrsa2324 import prepare
from qs_method import build_spatial_matrices, observed_qs, permutation_qs
from ssh_suite.baselines import histogram_bins, information
from ssh_suite.core import encode

FACTORS = ("AG_ECO3", "AG_ECO9", "MAJ_BASIN")


def write_baselines(data, repetitions, jobs):
    numba.set_num_threads(min(jobs, numba.config.NUMBA_NUM_THREADS))
    target = data["PCT_SAFN"].to_numpy(float)
    coordinates = [data[name].to_numpy(float) for name in ("LAT_DD83", "LON_DD83")]
    matrices = build_spatial_matrices(target, *coordinates)
    weights, squared_differences = matrices.weights, matrices.weighted_semisquared_difference

    rc_edges = np.histogram_bin_edges(target, bins="fd")
    rc_count = len(rc_edges) - 1
    rc_bins = np.minimum(np.searchsorted(rc_edges, target, side="right") - 1, rc_count - 1)
    bc_bins, _ = histogram_bins(target, 6)

    def information_scores(codes):
        rc = information(codes, rc_bins, rc_count)[0]["RC_2023"]
        bc = information(codes, bc_bins, 6)[0]["BC_2026"]
        return np.array([rc, bc])

    rows = []
    for factor in FACTORS:
        labels = data[factor].astype(str).to_numpy()
        sizes = np.sort(np.unique(labels, return_counts=True)[1])
        qs, gamma, _ = observed_qs(labels, weights, squared_differences)
        qs_null = permutation_qs(
            sizes, weights, squared_differences, gamma, repetitions, RANDOM_SEED,
            progress_label=factor,
        )
        codes, _ = encode(labels)
        scores = information_scores(codes)
        rng = np.random.default_rng(RANDOM_SEED)
        null = np.array([information_scores(rng.permutation(codes)) for _ in range(repetitions)])
        for method, value, draws in [
            ("q_s", qs, qs_null), ("R_C", scores[0], null[:, 0]), ("B_C", scores[1], null[:, 1])
        ]:
            exceedances = np.count_nonzero(draws >= value)
            p_value = (exceedances + 1) / (repetitions + 1)
            rows.append(dict(factor=factor, metric=method, observed=value, p_value=p_value,
                             significant=p_value < 0.05, permutations=repetitions))
    pd.DataFrame(rows).to_csv(TABLE_DIR / "baseline_fd.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "download", "prepare", "fd", "baselines", "ed-id"),
                        default="all")
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.permutations < 1000 or args.jobs < 1:
        parser.error("Use at least 1,000 permutations and one worker.")

    ensure_dirs()
    if args.stage in {"all", "download"}:
        download()
    if args.stage in {"all", "prepare"}:
        prepare()
    if args.stage in {"download", "prepare"}:
        return

    data = load_extended_data()
    if args.stage in {"all", "fd"}:
        rows = [run_scale(data, factor, permutations=args.permutations)[0] for factor in FACTORS]
        pd.concat(rows, ignore_index=True).to_csv(TABLE_DIR / "fd.csv", index=False)
    if args.stage in {"all", "baselines"}:
        write_baselines(data, args.permutations, args.jobs)
    if args.stage in {"all", "ed-id"}:
        _, ed, interaction = run_analysis(data)
        ed.to_csv(TABLE_DIR / "ecology_detector_results.csv", index=False)
        interaction.to_csv(TABLE_DIR / "interaction_detector_results.csv", index=False)


if __name__ == "__main__":
    main()
