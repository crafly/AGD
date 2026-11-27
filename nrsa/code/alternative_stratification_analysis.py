from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    FIGURE_DIR,
    METRICS,
    METRIC_LABELS,
    RAW_DIR,
    ROOT,
    TABLE_DIR,
    VALIDATION_DIR,
    compute_metrics,
    ensure_dirs,
    load_unique_sites,
    write_json,
)


PERMUTATIONS = 1_000
BOOTSTRAPS = 10_000
RANDOM_SEED = 20260908

SCHEMES = {
    "AG_ECO3": {"label": "AG_ECO3 (3 ecological regions)", "kind": "prespecified ecological baseline"},
    "AG_ECO9": {"label": "AG_ECO9 (9 ecological regions)", "kind": "prespecified ecological baseline"},
    "MAJ_BASIN": {"label": "Major basin (16)", "kind": "alternative hydrologic spatial"},
    "HUC2": {"label": "HUC2 hydrologic region (21)", "kind": "alternative hydrologic spatial"},
    "EPA_REG": {"label": "EPA administrative region (10)", "kind": "administrative spatial reference"},
    "AG_ECO3_PROTOCOL": {"label": "AG_ECO3 × protocol (6)", "kind": "ecology and sampling-protocol joint"},
    "PROTOCOL": {"label": "Sampling protocol (2)", "kind": "non-spatial design control"},
}

SCHEME_ORDER = list(SCHEMES)
ALTERNATIVE_SCHEMES = ["MAJ_BASIN", "HUC2", "EPA_REG", "AG_ECO3_PROTOCOL", "PROTOCOL"]


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def load_extended_data() -> pd.DataFrame:
    data = load_unique_sites()
    site = pd.read_csv(RAW_DIR / "nrsa2324_siteinfo.csv", low_memory=False)
    keys = ["UID", "SITE_ID", "VISIT_NO"]
    columns = keys + ["HUC2", "HUC2_NM", "MAJ_BASIN", "MAJ_BAS_NM", "EPA_REG"]
    extended = data.merge(site[columns], on=keys, how="left", validate="many_to_one")
    extended["AG_ECO3_PROTOCOL"] = extended["AG_ECO3"].astype(str) + " × " + extended["PROTOCOL"].astype(str)
    for scheme in SCHEME_ORDER:
        if extended[scheme].isna().any():
            raise AssertionError(f"Alternative scheme {scheme} contains missing labels.")
    if len(extended) != 1915 or extended["SITE_ID"].nunique() != 1915:
        raise AssertionError("The alternative analysis must use the same 1,915 unique sites.")
    return extended
