from __future__ import annotations

import numpy as np
import pandas as pd

from common import METRICS, METRIC_LABELS, TABLE_DIR, VALIDATION_DIR, compute_metrics, ensure_dirs, load_unique_sites


PERMUTATIONS = 1_000
RANDOM_SEED = 20260908


def run_scale(data: pd.DataFrame, scale: str, permutations: int = PERMUTATIONS, seed: int = RANDOM_SEED):
    y = data["PCT_SAFN"].to_numpy(float)
    labels = data[scale].to_numpy()
    observed = compute_metrics(y, labels)
    rng = np.random.default_rng(seed)
    distributions = {metric: np.empty(permutations, dtype=float) for metric in METRICS}
    for b in range(permutations):
        permuted = rng.permutation(labels)
        values = compute_metrics(y, permuted)
        for metric in METRICS:
            distributions[metric][b] = values[metric]

    rows = []
    for metric in METRICS:
        values = distributions[metric]
        rows.append({
            "scale": scale,
            "metric": metric,
            "metric_label": METRIC_LABELS[metric],
            "observed": observed[metric],
            "permutation_mean": float(np.mean(values)),
            "permutation_p2_5": float(np.quantile(values, 0.025)),
            "permutation_p97_5": float(np.quantile(values, 0.975)),
            "permutation_max": float(np.max(values)),
            "empirical_p": float((1 + np.count_nonzero(values >= observed[metric])) / (permutations + 1)),
            "permutations": permutations,
            "random_seed": seed,
        })
    return pd.DataFrame(rows), distributions


def main(permutations: int = PERMUTATIONS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    ensure_dirs()
    data = load_unique_sites()
    frames = []
    archive = {}
    for scale in ("AG_ECO3", "AG_ECO9"):
        frame, distributions = run_scale(data, scale, permutations=permutations, seed=seed)
        frames.append(frame)
        for metric, values in distributions.items():
            archive[f"{scale}_{metric}"] = values
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(TABLE_DIR / "permutation_results.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(VALIDATION_DIR / "permutation_distributions.npz", **archive)
    return result


if __name__ == "__main__":
    print(main().to_string(index=False))
