from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from .config import RunConfig, ensure_directories


def _field_names(workbook: Path, sheet: str) -> list[str]:
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    values = next(wb[sheet].iter_rows(min_row=1, max_row=1, values_only=True))
    wb.close()
    return [str(value) for value in values if value is not None]


def _zip_member(archive: zipfile.ZipFile, pattern: str) -> str:
    matches = [name for name in archive.namelist() if re.search(pattern, name, re.I)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one ZIP member matching {pattern!r}; got {matches}")
    return matches[0]


def _read_filtered_geo(
    archive: zipfile.ZipFile,
    member: str,
    names: list[str],
    cfg: RunConfig,
) -> pd.DataFrame:
    c = cfg.values["census"]
    keep: list[pd.DataFrame] = []
    with archive.open(member) as stream:
        chunks = pd.read_csv(
            stream,
            sep="|",
            header=None,
            names=names,
            dtype=str,
            chunksize=int(c["chunksize"]),
            low_memory=False,
        )
        for chunk in chunks:
            mask = (
                chunk["SUMLEV"].eq(c["block_sumlev"])
                & chunk["STATE"].eq(c["state_fips"])
                & chunk["COUNTY"].eq(c["county_fips"])
                & chunk["PLACE"].eq(c["chicago_place_fips"])
            )
            if mask.any():
                keep.append(chunk.loc[mask].copy())
    if not keep:
        raise ValueError("No Chicago block records found in the PL geoheader")
    return pd.concat(keep, ignore_index=True)


def _read_segment_rows(
    archive: zipfile.ZipFile,
    member: str,
    names: list[str],
    logrecnos: set[str],
    chunksize: int,
) -> pd.DataFrame:
    keep: list[pd.DataFrame] = []
    with archive.open(member) as stream:
        chunks = pd.read_csv(
            stream,
            sep="|",
            header=None,
            names=names,
            dtype=str,
            chunksize=chunksize,
            low_memory=False,
        )
        for chunk in chunks:
            selected = chunk["LOGRECNO"].isin(logrecnos)
            if selected.any():
                keep.append(chunk.loc[selected].copy())
    if not keep:
        raise ValueError("No matching Segment 1 records found")
    return pd.concat(keep, ignore_index=True)


def construct_five_categories(frame: pd.DataFrame, fields: dict[str, str]) -> pd.DataFrame:
    required = [
        fields["total"],
        fields["hispanic"],
        fields["not_hispanic"],
        fields["nh_white"],
        fields["nh_black"],
        fields["nh_asian"],
    ]
    data = frame[required].apply(pd.to_numeric, errors="raise").astype("int64")
    out = pd.DataFrame(index=frame.index)
    out["total_pop"] = data[fields["total"]]
    out["nh_white"] = data[fields["nh_white"]]
    out["nh_black"] = data[fields["nh_black"]]
    out["hispanic"] = data[fields["hispanic"]]
    out["nh_asian"] = data[fields["nh_asian"]]
    out["nh_other"] = (
        data[fields["not_hispanic"]]
        - out["nh_white"]
        - out["nh_black"]
        - out["nh_asian"]
    )
    if (out < 0).any().any():
        raise ValueError("Negative population count after P2 category construction")
    if not (
        data[fields["hispanic"]] + data[fields["not_hispanic"]]
    ).equals(out["total_pop"]):
        raise ValueError("P0020002 + P0020003 != P0020001")
    category_sum = out[["nh_white", "nh_black", "hispanic", "nh_asian", "nh_other"]].sum(axis=1)
    if not category_sum.equals(out["total_pop"]):
        raise ValueError("Five mutually exclusive categories do not sum to total population")
    return out


def preprocess_census(cfg: RunConfig) -> Path:
    ensure_directories(cfg)
    raw = cfg.path("raw")
    processed = cfg.path("processed")
    field_book = raw / cfg.values["sources"]["census_field_names"]["filename"]
    pl_zip = raw / cfg.values["sources"]["census_pl_zip"]["filename"]
    geo_names = _field_names(field_book, "2020 P.L. Geoheader Fields")
    seg1_names = _field_names(field_book, "2020 P.L. Segment 1 Fields")

    with zipfile.ZipFile(pl_zip) as archive:
        geo_member = _zip_member(archive, r"ilgeo2020\.pl$")
        seg1_member = _zip_member(archive, r"il000012020\.pl$")
        geo = _read_filtered_geo(archive, geo_member, geo_names, cfg)
        geo["LOGRECNO"] = geo["LOGRECNO"].str.zfill(7)
        seg1 = _read_segment_rows(
            archive,
            seg1_member,
            seg1_names,
            set(geo["LOGRECNO"]),
            int(cfg.values["census"]["chunksize"]),
        )
    seg1["LOGRECNO"] = seg1["LOGRECNO"].str.zfill(7)
    if geo["LOGRECNO"].duplicated().any() or seg1["LOGRECNO"].duplicated().any():
        raise ValueError("Duplicate LOGRECNO in Chicago block extraction")
    merged = geo.merge(seg1, on="LOGRECNO", how="left", validate="one_to_one", suffixes=("", "_seg1"))
    if merged[cfg.values["census"]["fields"]["total"]].isna().any():
        raise ValueError("Chicago geoheader records missing Segment 1 matches")

    merged["block_geoid"] = (
        merged["STATE"].str.zfill(2)
        + merged["COUNTY"].str.zfill(3)
        + merged["TRACT"].str.zfill(6)
        + merged["BLOCK"].str.zfill(4)
    )
    if merged["block_geoid"].str.len().ne(15).any() or merged["block_geoid"].duplicated().any():
        raise ValueError("Invalid or duplicate 15-digit block GEOID")
    counts = construct_five_categories(merged, cfg.values["census"]["fields"])
    result = pd.concat(
        [
            merged[["block_geoid", "LOGRECNO", "INTPTLAT", "INTPTLON"]].reset_index(drop=True),
            counts.reset_index(drop=True),
        ],
        axis=1,
    )
    result["INTPTLAT"] = pd.to_numeric(result["INTPTLAT"], errors="raise")
    result["INTPTLON"] = pd.to_numeric(result["INTPTLON"], errors="raise")
    output = processed / "blocks_population.parquet"
    result.to_parquet(output, index=False)

    category_columns = cfg.categories
    total = int(result["total_pop"].sum())
    audit = {
        "n_blocks": int(len(result)),
        "duplicate_block_geoids": int(result["block_geoid"].duplicated().sum()),
        "duplicate_logrecnos": int(result["LOGRECNO"].duplicated().sum()),
        "n_zero_population_blocks": int(result["total_pop"].eq(0).sum()),
        "city_total_population": total,
        "expected_city_population_reference": int(cfg.values["project"]["expected_city_population"]),
        "difference_from_reference": total - int(cfg.values["project"]["expected_city_population"]),
        "category_totals": {key: int(value) for key, value in result[category_columns].sum().items()},
        "five_category_sum": int(result[category_columns].to_numpy().sum()),
        "population_conservation_pass": int(result[category_columns].to_numpy().sum()) == total,
        "field_mapping": cfg.values["census"]["fields"],
    }
    (processed / "census_population_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if not audit["population_conservation_pass"]:
        raise ValueError("Citywide population conservation failed")
    return output
