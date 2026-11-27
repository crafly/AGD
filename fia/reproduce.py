"""Run the published FIA analysis with the original graph and score routines."""

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd

import graph
import preprocess
import resampling
from common import CFG, FACTORS, encoding, load_data, rng, sha
from swmi import get_graph, weighted_scores

FROZEN = ROOT / "data/frozen/plots.parquet"
FROZEN_SHA256 = "b964069c60f2b47c30cfb3390f54df6ad59cd789499e2178beaf5ca57a69fccf"


def prepare(manuscript):
    processed = ROOT / "data/processed/plots.parquet"
    if sha(FROZEN) != FROZEN_SHA256:
        raise ValueError("The frozen FIA analysis input failed its SHA-256 check.")
    if manuscript is None:
        shutil.copyfile(FROZEN, processed)
    else:
        inventory = ROOT / "metadata/usfs_ecoregions_2007.txt"
        subprocess.run([
            "pdftotext", "-layout", str(ROOT / "data/raw/usfs_ecoregions_2007.pdf"), str(inventory)
        ], check=True)
        paper = ROOT / "input/current_adgd.pdf"
        paper.parent.mkdir(exist_ok=True)
        if manuscript.resolve() != paper:
            shutil.copyfile(manuscript, paper)
        CFG["paper_sha256"] = sha(paper)
        preprocess.main()
        pd.testing.assert_frame_equal(load_data(), pd.read_parquet(FROZEN))
    plots = load_data()
    if len(plots) != 86983 or plots["Y_FTG"].nunique() != 31:
        raise ValueError("The FIA input must contain 86,983 plots and 31 forest type groups.")
    graph.main()


def write_swmi(permutations, workers):
    categories, target, partitions, _ = encoding(load_data())
    ptr, indices = get_graph(CFG["graph_primary_k"])

    def evaluate(labels):
        n_strata = int(labels.max()) + 1
        return weighted_scores(ptr, indices, labels, target, n_strata, len(categories))

    evaluate(partitions[FACTORS[0]])

    def process(factor_index):
        factor = FACTORS[factor_index]
        labels = partitions[factor]
        value = evaluate(labels)[0]
        draws = np.array([
            evaluate(rng(1, factor_index, rep).permutation(labels))[0]
            for rep in range(permutations)
        ])
        if not np.isfinite(value) or not np.isfinite(draws).all():
            raise ValueError(f"Undefined SWMI for {factor}.")
        exceedances = int(np.count_nonzero(draws >= value))
        p_value = (exceedances + 1) / (permutations + 1)
        return dict(factor=factor, metric="SWMI", observed=value, k=exceedances,
                    J=permutations, p=p_value, significant=p_value < CFG["alpha"])

    with ThreadPoolExecutor(max_workers=min(workers, len(FACTORS))) as executor:
        rows = list(executor.map(process, range(len(FACTORS))))
    pd.DataFrame(rows).to_csv(ROOT / "results/baselines/swmi_fd.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "fd", "ed-id", "swmi"), default="all")
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=CFG["workers"])
    parser.add_argument("--raw-manuscript", type=Path,
                        help="Rebuild the frozen input from downloaded FIADB files and a local AGD PDF.")
    args = parser.parse_args()
    if args.permutations < 1000 or args.workers < 1:
        parser.error("Use at least 1,000 permutations and one worker.")
    for name in ("data/processed", "metadata", "checkpoints", "results/baselines",
                 "results/fd", "results/ed", "results/id"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)

    CFG["permutations"] = args.permutations
    CFG["workers"] = args.workers
    if args.stage in {"all", "prepare"}:
        prepare(args.raw_manuscript)
    if args.stage in {"all", "fd"}:
        resampling.fd()
    if args.stage in {"all", "ed-id"}:
        resampling.bootstrap()
    if args.stage in {"all", "swmi"}:
        write_swmi(args.permutations, args.workers)


if __name__ == "__main__":
    main()
