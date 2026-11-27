from __future__ import annotations

import pandas as pd

from common import PROCESSED_DIR, RAW_DIR, TABLE_DIR, ensure_dirs


KEEP_COLUMNS = [
    "UID", "SITE_ID", "VISIT_NO", "DATE_COL", "YEAR", "EVAL_CAT", "PCT_SAFN",
    "PROTOCOL", "AG_ECO3", "AG_ECO3_NM", "AG_ECO9", "AG_ECO9_NM",
    "LAT_DD83", "LON_DD83",
]

EXPECTED_AUDIT = {
    "valid_2023": 958,
    "valid_2024": 995,
    "valid_total": 1953,
    "duplicate_site_rows": 38,
    "duplicate_site_ids": 38,
    "unique_sites": 1915,
}


def prepare(return_valid: bool = False):
    ensure_dirs()
    physical_path = RAW_DIR / "nrsa2324_physicalhabitat_metrics.csv"
    site_path = RAW_DIR / "nrsa2324_siteinfo.csv"
    physical = pd.read_csv(physical_path, low_memory=False)
    site = pd.read_csv(site_path, low_memory=False)

    keys = ["UID", "SITE_ID", "VISIT_NO"]
    physical_part = physical[keys + ["PCT_SAFN", "PROTOCOL"]].copy()
    site_part = site[
        keys + ["DATE_COL", "YEAR", "EVAL_CAT", "AG_ECO3", "AG_ECO3_NM",
                "AG_ECO9", "AG_ECO9_NM", "LAT_DD83", "LON_DD83"]
    ].copy()
    for key in keys:
        if physical_part[key].dtype != site_part[key].dtype:
            raise TypeError(
                f"Join key type mismatch for {key}: "
                f"{physical_part[key].dtype} != {site_part[key].dtype}"
            )

    merged = physical_part.merge(site_part, on=keys, how="left", validate="many_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise AssertionError("Some physical-habitat rows did not match siteinfo on UID/SITE_ID/VISIT_NO.")
    merged = merged.drop(columns="_merge")

    audit_rows = [
        {"check": "physical_raw_rows", "actual": len(physical), "expected": "", "pass": True},
        {"check": "siteinfo_raw_rows", "actual": len(site), "expected": "", "pass": True},
        {"check": "merged_rows", "actual": len(merged), "expected": len(physical), "pass": len(merged) == len(physical)},
    ]

    data = merged.loc[merged["VISIT_NO"].eq(1)].copy()
    audit_rows.append({"check": "after_visit_no_1", "actual": len(data), "expected": "", "pass": True})
    data = data.loc[data["EVAL_CAT"].eq("Target_Sampled")].copy()
    audit_rows.append({"check": "after_target_sampled", "actual": len(data), "expected": "", "pass": True})
    data = data.loc[data["PCT_SAFN"].notna()].copy()
    audit_rows.append({"check": "after_pct_safn_nonmissing", "actual": len(data), "expected": 1953, "pass": len(data) == 1953})
    data = data.loc[data["AG_ECO3"].notna() & data["AG_ECO9"].notna()].copy()
    audit_rows.append({"check": "after_ecoregion_nonmissing", "actual": len(data), "expected": 1953, "pass": len(data) == 1953})

    data["DATE_COL"] = pd.to_datetime(data["DATE_COL"], errors="raise")
    data = data.sort_values(["DATE_COL", "UID"], kind="mergesort").reset_index(drop=True)
    if not data["PCT_SAFN"].between(0, 100, inclusive="both").all():
        raise AssertionError("PCT_SAFN contains values outside [0, 100].")

    year_counts = data["YEAR"].value_counts().to_dict()
    duplicate_rows = int(data.duplicated("SITE_ID", keep="first").sum())
    duplicate_ids = int(data.loc[data.duplicated("SITE_ID", keep=False), "SITE_ID"].nunique())
    unique = data.drop_duplicates("SITE_ID", keep="first").reset_index(drop=True)

    observed = {
        "valid_2023": int(year_counts.get(2023, 0)),
        "valid_2024": int(year_counts.get(2024, 0)),
        "valid_total": len(data),
        "duplicate_site_rows": duplicate_rows,
        "duplicate_site_ids": duplicate_ids,
        "unique_sites": len(unique),
    }
    for check, expected in EXPECTED_AUDIT.items():
        actual = observed[check]
        audit_rows.append({"check": check, "actual": actual, "expected": expected, "pass": actual == expected})
        if actual != expected:
            raise AssertionError(f"Audit failed for {check}: actual={actual}, expected={expected}")

    eco3_expected = {"EHIGH": 520, "PLNLOW": 946, "WMTNS": 449}
    eco9_expected = {"CPL": 270, "NAP": 251, "NPL": 98, "SAP": 269, "SPL": 139,
                     "TPL": 257, "UMW": 182, "WMT": 276, "XER": 173}
    for code, expected in eco3_expected.items():
        actual = int((unique["AG_ECO3"] == code).sum())
        audit_rows.append({"check": f"AG_ECO3_{code}_n", "actual": actual, "expected": expected, "pass": actual == expected})
    for code, expected in eco9_expected.items():
        actual = int((unique["AG_ECO9"] == code).sum())
        audit_rows.append({"check": f"AG_ECO9_{code}_n", "actual": actual, "expected": expected, "pass": actual == expected})

    unique[KEEP_COLUMNS].to_csv(PROCESSED_DIR / "nrsa2324_unique_sites.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit_rows).to_csv(TABLE_DIR / "data_audit.csv", index=False, encoding="utf-8-sig")
    return (unique[KEEP_COLUMNS], data[KEEP_COLUMNS]) if return_valid else unique[KEEP_COLUMNS]


if __name__ == "__main__":
    result = prepare()
    print(f"Prepared {len(result)} unique spatial sites.")

