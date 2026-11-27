"""Prepare the NRSA analysis input or run the paper experiments from it."""

import argparse
from pathlib import Path

import pandas as pd

import reproduce

INPUT_PATH = Path(__file__).resolve().parent / "data/processed/extended_sites.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run"), default="run")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    reproduce.ensure_dirs()
    if args.stage == "prepare":
        reproduce.prepare()
        reproduce.load_extended_data().to_parquet(INPUT_PATH, index=False)
        return

    data = pd.read_parquet(INPUT_PATH)
    permutations = 1000
    fd_rows = [
        reproduce.run_scale(data, factor, permutations=permutations)[0]
        for factor in reproduce.FACTORS
    ]
    tables = reproduce.TABLE_DIR
    pd.concat(fd_rows, ignore_index=True).to_csv(tables / "fd.csv", index=False)
    reproduce.write_baselines(data, permutations, args.jobs)
    _, ecology, interaction = reproduce.run_analysis(data)
    ecology.to_csv(tables / "ecology_detector_results.csv", index=False)
    interaction.to_csv(tables / "interaction_detector_results.csv", index=False)


if __name__ == "__main__":
    main()
