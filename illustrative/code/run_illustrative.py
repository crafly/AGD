import argparse
import csv
from pathlib import Path
import numpy as np

from base import search_eqclass
from stat_measure import MEASURES, relative_entropy_continuous

def load(path, nominal):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = out.setdefault(
                r["dataset_id"],
                {"name": r["dataset_name"], "s": [], "y": []}
            )
            d["s"].append(r["stratum"])
            d["y"].append(r["y"] if nominal else float(r["y"]))
    return out

def permutation_test(measure, s, y, continuous, J, seed):
    """
    Strictly follows Stage 3 of the manuscript:
    fix y and permute the stratum labels s.
    """
    s = np.asarray(s, dtype=object)
    y = np.asarray(y, dtype=object)

    observed_eq, _ = search_eqclass(s.reshape(-1, 1))

    if continuous:
        y_eval = y.astype(float)
        observed = measure(len(y), observed_eq, y_eval)
    else:
        _, dec_labels = search_eqclass(y.reshape(-1, 1))
        y_eval = dec_labels.tolist()
        observed = measure(len(y), observed_eq, y_eval)

    rng = np.random.default_rng(seed)
    k = 0

    for _ in range(J):
        s_perm = rng.permutation(s)
        perm_eq, _ = search_eqclass(s_perm.reshape(-1, 1))
        value = measure(len(y), perm_eq, y_eval)
        if value >= observed - 1e-15:
            k += 1

    return float(observed), float((k + 1.0) / (J + 1.0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--out", default="../results/illustrative_results.csv")
    parser.add_argument("--J", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    cont = load(data_dir / "illustrative_continuous_final.csv", False)
    nom = load(data_dir / "illustrative_nominal_final.csv", True)

    rows = []
    continuous_measures = {
        name: MEASURES[name] for name in ("mean", "median", "qstatistics", "cv", "iqr")
    }
    continuous_measures["R_C"] = relative_entropy_continuous
    # Retain the seed offsets used in Table III after dropping complementary entropy.
    nominal_measures = {"mode": 0, "shannon": 1, "gini": 3}

    for di, dataset_id in enumerate(sorted(cont)):
        d = cont[dataset_id]
        for mi, (name, measure) in enumerate(continuous_measures.items()):
            value, p = permutation_test(
                measure, d["s"], d["y"], True, args.J,
                args.seed + di * 100 + mi
            )
            rows.append([
                dataset_id, d["name"], "continuous", name,
                value, p, p < 0.05
            ])

    for di, dataset_id in enumerate(sorted(nom)):
        d = nom[dataset_id]
        for name, mi in nominal_measures.items():
            value, p = permutation_test(
                MEASURES[name], d["s"], d["y"], False, args.J,
                args.seed + 10000 + di * 100 + mi
            )
            rows.append([
                dataset_id, d["name"], "nominal", name,
                value, p, p < 0.05
            ])
            if name == "shannon":
                # AGD Eq. (12): R_N and S_H are the same statistic and test.
                rows.append([
                    dataset_id, d["name"], "nominal", "R_N",
                    value, p, p < 0.05
                ])

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset_id", "dataset_name", "target_type", "measure",
            "ssh_value", "p_value", "significant_at_0.05"
        ])
        w.writerows(rows)

    print("Saved:", args.out)
