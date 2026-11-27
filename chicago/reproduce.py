"""Run the published Chicago Census analysis with the original modules."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from chicago_adgd.analysis import run_analysis
from chicago_adgd.baseline_analysis import run_baseline_analysis
from chicago_adgd.census import preprocess_census
from chicago_adgd.config import load_config
from chicago_adgd.download import download_sources
from chicago_adgd.geography import assign_geographies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "download", "prepare", "main", "baselines"),
                        default="all")
    parser.add_argument("--permutations", type=int, default=10_000)
    args = parser.parse_args()
    if args.permutations < 1000:
        parser.error("Use at least 1,000 permutations.")

    config = load_config(ROOT / "config/default.yaml")
    config.values["analysis"]["permutation_repetitions"] = args.permutations
    if args.stage in {"all", "download"}:
        download_sources(config)
    if args.stage in {"all", "prepare"}:
        preprocess_census(config)
        assign_geographies(config)
    if args.stage in {"all", "main"}:
        print(run_analysis(config), flush=True)
    if args.stage in {"all", "baselines"}:
        print(run_baseline_analysis(config), flush=True)


if __name__ == "__main__":
    main()
