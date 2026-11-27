"""Prepare the Natural Earth analysis input or run the paper experiments from it."""

import argparse
from pathlib import Path

import pandas as pd

from ssh_suite.data import prepare
from ssh_suite.inference import (
    baseline_experiment,
    descriptives,
    main_ed_id,
    main_fd,
    main_robustness,
)

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "data/processed/analysis_data.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run"), default="run")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--qs-permutation", choices=("both", "labels"), default="both")
    args = parser.parse_args()

    if args.stage == "prepare":
        frame, _, _ = prepare(args.data_dir)
        INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(INPUT_PATH, index=False)
        return

    frame = pd.read_parquet(INPUT_PATH)
    output = args.results_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty results directory.")
    main_dir, baseline_dir, data_dir = (output / name for name in ("main", "baselines", "data"))
    for directory in (main_dir, baseline_dir, data_dir):
        directory.mkdir()

    permutations, bootstraps, seed, alpha = 1000, 10000, 20260918, 0.05
    descriptives(frame, data_dir)
    main_fd(frame, main_dir, permutations, seed, alpha)
    main_ed_id(frame, main_dir, bootstraps, seed, alpha)
    main_robustness(frame, main_dir, permutations, bootstraps, bootstraps, seed, alpha)
    baseline_experiment(
        frame, baseline_dir, permutations, seed, alpha, 6, args.jobs, False,
        args.qs_permutation, False,
    )


if __name__ == "__main__":
    main()
