from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import RunConfig, ensure_directories


def _pick_field(columns: Iterable[str], candidates: Iterable[str]) -> str:
    lookup = {str(column).lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(f"None of {list(candidates)} found in columns {list(columns)}")


def _id_string(series: pd.Series, width: int | None = None) -> pd.Series:
    values = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if width:
        values = values.str.zfill(width)
    return values


def _canonical_geo_name(value: object) -> str:
    """Canonical key for joining official geography names across publishers."""
    return re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())


def _load_target(path: Path, target: str) -> gpd.GeoDataFrame:
    frame = gpd.read_file(path)
    if frame.crs is None:
        raise ValueError(f"Missing CRS in {path}")
    if target == "community_area":
        field = _pick_field(frame.columns, ["area_numbe", "area_num_1", "area_num", "comarea"])
        frame[target] = _id_string(frame[field], 2)
        name_field = _pick_field(frame.columns, ["community", "community_name", "name"])
        frame["community_area_name_key"] = frame[name_field].map(_canonical_geo_name)
    elif target == "ward":
        field = _pick_field(frame.columns, ["ward", "ward_num", "ward_numbe"])
        frame[target] = _id_string(frame[field], 2)
    elif target == "police_district":
        field = _pick_field(frame.columns, ["dist_num", "district", "dist", "dist_label"])
        frame[target] = _id_string(frame[field], 2)
    else:
        raise ValueError(target)
    if frame[target].duplicated().any():
        frame = frame.dissolve(by=target, as_index=False)
    keep = [target, "geometry"]
    if target == "community_area":
        keep.insert(1, "community_area_name_key")
    return frame[keep]


def _point_assign(
    blocks: pd.DataFrame,
    polygons: gpd.GeoDataFrame,
    label: str,
) -> tuple[pd.Series, pd.DataFrame]:
    points = gpd.GeoDataFrame(
        blocks[["block_geoid"]].copy(),
        geometry=gpd.points_from_xy(blocks["INTPTLON"], blocks["INTPTLAT"]),
        crs="EPSG:4326",
    ).to_crs(polygons.crs)
    joined = gpd.sjoin(points, polygons[[label, "geometry"]], how="left", predicate="within")
    duplicates = joined[joined.index.duplicated(keep=False)].copy()
    if not duplicates.empty:
        duplicates = duplicates.sort_values(["block_geoid", label]).drop_duplicates("block_geoid")
        joined = joined[~joined.index.duplicated(keep=False)]
        joined = pd.concat([joined, duplicates], axis=0).sort_index()
    assigned = joined[label].reindex(points.index)
    audit = blocks[["block_geoid", "total_pop"]].copy()
    audit[label] = assigned.to_numpy()
    audit["unmatched"] = audit[label].isna()
    audit["duplicate_point_matches_resolved"] = audit["block_geoid"].isin(
        set(duplicates.get("block_geoid", pd.Series(dtype=str)))
    )
    return assigned.astype("string"), audit


def _read_long_crosswalk(
    path: Path,
    target_column: str,
    output_name: str,
    width: int = 2,
    value_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"ChiBlocks2020": str, target_column: str})
    required = {target_column, "ChiBlocks2020", "source_frac", "area"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns in {path}: {sorted(required - set(frame.columns))}")
    out = frame.rename(
        columns={target_column: output_name, "ChiBlocks2020": "block_geoid"}
    )[["block_geoid", output_name, "source_frac", "area"]].copy()
    out["block_geoid"] = _id_string(out["block_geoid"], 15)
    if value_mapping is None:
        out[output_name] = _id_string(out[output_name], width)
    else:
        source_values = out[output_name].copy()
        out[output_name] = source_values.map(_canonical_geo_name).map(value_mapping)
        if out[output_name].isna().any():
            missing = sorted(source_values.loc[out[output_name].isna()].dropna().unique().tolist())
            raise ValueError(
                f"Unmapped {output_name} names in crosswalk: {missing[:20]}"
            )
        out[output_name] = _id_string(out[output_name], width)
    out["source_frac"] = pd.to_numeric(out["source_frac"], errors="raise")
    out["area"] = pd.to_numeric(out["area"], errors="raise")
    return out[out["area"] > 0].copy()


def _normalize_crosswalk(crosswalk: pd.DataFrame, label: str) -> pd.DataFrame:
    grouped = (
        crosswalk.groupby(["block_geoid", label], as_index=False, observed=True)
        .agg(source_frac_raw=("source_frac", "sum"), intersection_area=("area", "sum"))
    )
    totals = grouped.groupby("block_geoid")["source_frac_raw"].transform("sum")
    if (totals <= 0).any():
        raise ValueError(f"Nonpositive source-fraction sum in {label} crosswalk")
    grouped["source_frac"] = grouped["source_frac_raw"] / totals
    return grouped


def _maximum_overlap(crosswalk: pd.DataFrame, label: str) -> tuple[pd.Series, pd.DataFrame]:
    ordered = crosswalk.sort_values(
        ["block_geoid", "source_frac", label], ascending=[True, False, True]
    )
    chosen = ordered.drop_duplicates("block_geoid").set_index("block_geoid")[label]
    stats = crosswalk.groupby("block_geoid", as_index=False).agg(
        n_target_matches=(label, "nunique"),
        source_fraction_sum_raw=("source_frac_raw", "sum"),
        maximum_source_fraction=("source_frac", "max"),
    )
    return chosen.astype("string"), stats


def _ward_area_crosswalk(
    blocks: pd.DataFrame,
    tiger_zip: Path,
    wards: gpd.GeoDataFrame,
    projected_crs: str,
) -> pd.DataFrame:
    block_shapes = gpd.read_file(f"zip://{tiger_zip}")
    geoid_field = _pick_field(block_shapes.columns, ["GEOID20", "GEOID"])
    block_shapes["block_geoid"] = _id_string(block_shapes[geoid_field], 15)
    block_shapes = block_shapes[block_shapes["block_geoid"].isin(set(blocks["block_geoid"]))]
    block_shapes = block_shapes[["block_geoid", "geometry"]].to_crs(projected_crs)
    block_shapes["geometry"] = block_shapes.geometry.make_valid()
    block_shapes["block_area"] = block_shapes.geometry.area
    wards_projected = wards.to_crs(projected_crs)
    wards_projected["geometry"] = wards_projected.geometry.make_valid()
    intersections = gpd.overlay(
        block_shapes,
        wards_projected[["ward", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    intersections["area"] = intersections.geometry.area
    intersections["source_frac"] = intersections["area"] / intersections["block_area"]
    return _normalize_crosswalk(
        intersections[["block_geoid", "ward", "source_frac", "area"]], "ward"
    )


def _side_crosswalk(ca_crosswalk: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    out = ca_crosswalk.merge(mapping, on="community_area", how="left", validate="many_to_one")
    if out["chicago_side"].isna().any():
        raise ValueError("Community-area crosswalk contains unmapped side IDs")
    out = out.groupby(["block_geoid", "chicago_side"], as_index=False).agg(
        source_frac_raw=("source_frac_raw", "sum"),
        source_frac=("source_frac", "sum"),
        intersection_area=("intersection_area", "sum"),
    )
    totals = out.groupby("block_geoid")["source_frac"].transform("sum")
    out["source_frac"] = out["source_frac"] / totals
    return out


def _validate_boundary_versions(cfg: RunConfig) -> dict[str, object]:
    raw = cfg.path("raw")
    ward_meta = json.loads((raw / "wards_2015_2023_metadata.json").read_text(encoding="utf-8"))
    ward_text = f"{ward_meta.get('name', '')} {ward_meta.get('description', '')} " \
        f"{json.dumps(ward_meta.get('metadata', {}))}"
    ward_pass = "2015" in ward_text and "2023" in ward_text
    police_meta = json.loads((raw / "police_districts_current_metadata.json").read_text(encoding="utf-8"))
    police_text = json.dumps(police_meta)
    police_source_pass = "PoliceDistrictDec2012" in police_text
    zenodo = json.loads((raw / "zenodo_18111458.json").read_text(encoding="utf-8"))
    zenodo_id_pass = str(zenodo.get("id")) == "18111458"
    result = {
        "ward_2015_2023_metadata_pass": ward_pass,
        "ward_name": ward_meta.get("name"),
        "police_source_is_PoliceDistrictDec2012": police_source_pass,
        "zenodo_record_id_pass": zenodo_id_pass,
        "police_vintage_interpretation": (
            "Zenodo uses the City current boundary layer; City metadata identifies its source "
            "as PoliceDistrictDec2012. The separately archived CPD map is dated 23-Apr-2020. "
            "This supports the post-Dec-2012 22-district system in force in 2020, but the "
            "Zenodo file itself is not labelled as a frozen 2020 historical vector."
        ),
    }
    if not all([ward_pass, police_source_pass, zenodo_id_pass]):
        raise ValueError(f"Boundary-version validation failed: {result}")
    return result


def assign_geographies(cfg: RunConfig) -> Path:
    ensure_directories(cfg)
    raw, processed = cfg.path("raw"), cfg.path("processed")
    blocks = pd.read_parquet(processed / "blocks_population.parquet")
    sides = pd.read_csv(
        cfg.root / "data" / "sides_mapping.csv",
        dtype={"community_area": str, "chicago_side": str},
    )
    sides["community_area"] = _id_string(sides["community_area"], 2)
    expected_ca = {f"{number:02d}" for number in range(1, 78)}
    if len(sides) != 77 or set(sides["community_area"]) != expected_ca or sides["community_area"].duplicated().any():
        raise ValueError("Chicago Sides mapping must contain community areas 01-77 exactly once")
    if sides["chicago_side"].nunique() != 9:
        raise ValueError("Chicago Sides mapping must contain exactly 9 sides")

    community = _load_target(raw / "community_areas.geojson", "community_area")
    wards = _load_target(raw / "wards_2015_2023.geojson", "ward")
    police = _load_target(raw / "PoliceDistricts.shp", "police_district")
    expected = cfg.values["project"]["expected_layers"]
    observed_geometry_counts = {
        "community_area": int(community["community_area"].nunique()),
        "ward": int(wards["ward"].nunique()),
        "police_district": int(police["police_district"].nunique()),
    }
    for label in ("community_area", "ward", "police_district"):
        if observed_geometry_counts[label] != int(expected[label]):
            raise ValueError(f"Unexpected {label} feature count: {observed_geometry_counts[label]}")

    ca_point, ca_point_audit = _point_assign(blocks, community, "community_area")
    ward_point, ward_point_audit = _point_assign(blocks, wards, "ward")
    police_point, police_point_audit = _point_assign(blocks, police, "police_district")

    community_name_mapping = (
        community[["community_area_name_key", "community_area"]]
        .drop_duplicates()
        .set_index("community_area_name_key")["community_area"]
        .to_dict()
    )
    if len(community_name_mapping) != 77:
        raise ValueError("Official Community Area name-to-number mapping must contain 77 names")
    ca_x = _normalize_crosswalk(
        _read_long_crosswalk(
            raw / "ChiBlocks2020-CommunityAreas_full_crosswalk.csv",
            "CommunityAreas",
            "community_area",
            value_mapping=community_name_mapping,
        ),
        "community_area",
    )
    police_x = _normalize_crosswalk(
        _read_long_crosswalk(
            raw / "ChiBlocks2020-PoliceDistricts_full_crosswalk.csv",
            "PoliceDistricts",
            "police_district",
        ),
        "police_district",
    )
    ca_x = ca_x[ca_x["block_geoid"].isin(set(blocks["block_geoid"]))].copy()
    police_x = police_x[police_x["block_geoid"].isin(set(blocks["block_geoid"]))].copy()
    ward_x = _ward_area_crosswalk(
        blocks,
        raw / "tl_2020_17031_tabblock20.zip",
        wards,
        cfg.values["geography"]["projected_crs"],
    )
    ca_max, ca_stats = _maximum_overlap(ca_x, "community_area")
    ward_max, ward_stats = _maximum_overlap(ward_x, "ward")
    police_max, police_stats = _maximum_overlap(police_x, "police_district")

    labels = blocks.copy()
    labels["community_area"] = ca_point.to_numpy()
    labels["ward"] = ward_point.to_numpy()
    labels["police_district"] = labels["block_geoid"].map(police_max)
    labels["chicago_side"] = labels["community_area"].map(
        sides.set_index("community_area")["chicago_side"]
    )
    populated = labels["total_pop"] > 0
    main_assignment_audit = []
    for label in ("community_area", "chicago_side", "ward", "police_district"):
        main_assignment_audit.append(
            {
                "stratification": label,
                "blocks_total": int(len(labels)),
                "duplicate_block_geoids": int(labels["block_geoid"].duplicated().sum()),
                "unmatched_blocks_all": int(labels[label].isna().sum()),
                "unmatched_positive_population_blocks": int((populated & labels[label].isna()).sum()),
                "unmatched_population": int(labels.loc[populated & labels[label].isna(), "total_pop"].sum()),
                "matched_population": int(labels.loc[labels[label].notna(), "total_pop"].sum()),
                "city_population": int(labels["total_pop"].sum()),
            }
        )
        if labels.loc[populated, label].isna().any():
            missing_pop = int(labels.loc[populated & labels[label].isna(), "total_pop"].sum())
            raise ValueError(f"Populated blocks unmatched for {label}: population={missing_pop}")

    labels.to_parquet(processed / "blocks_with_main_labels.parquet", index=False)
    pd.DataFrame(main_assignment_audit).to_csv(
        processed / "main_assignment_audit.csv", index=False
    )
    ca_x.to_parquet(processed / "crosswalk_community_area_area.parquet", index=False)
    ward_x.to_parquet(processed / "crosswalk_ward_area.parquet", index=False)
    police_x.to_parquet(processed / "crosswalk_police_district_area.parquet", index=False)
    _side_crosswalk(ca_x, sides).to_parquet(
        processed / "crosswalk_chicago_side_area.parquet", index=False
    )

    alternative = pd.DataFrame({"block_geoid": blocks["block_geoid"]})
    alternative["community_area_point"] = ca_point.to_numpy()
    alternative["community_area_max_overlap"] = alternative["block_geoid"].map(ca_max)
    alternative["ward_point"] = ward_point.to_numpy()
    alternative["ward_max_overlap"] = alternative["block_geoid"].map(ward_max)
    alternative["police_district_point"] = police_point.to_numpy()
    alternative["police_district_max_overlap"] = alternative["block_geoid"].map(police_max)
    alternative.to_parquet(processed / "block_assignment_alternatives.parquet", index=False)

    tolerance = float(cfg.values["geography"]["cross_boundary_tolerance"])
    cross_boundary_rows = []
    for label, crosswalk, stats in (
        ("community_area", ca_x, ca_stats),
        ("ward", ward_x, ward_stats),
        ("police_district", police_x, police_stats),
    ):
        affected = stats.loc[stats["n_target_matches"] > 1, "block_geoid"]
        affected_blocks = blocks[blocks["block_geoid"].isin(set(affected))]
        raw_sum = stats["source_fraction_sum_raw"]
        cross_boundary_rows.append(
            {
                "stratification": label,
                "cross_boundary_blocks": int(len(affected_blocks)),
                "cross_boundary_population": int(affected_blocks["total_pop"].sum()),
                "blocks_with_raw_share_sum_not_one": int((np.abs(raw_sum - 1.0) > tolerance).sum()),
                "minimum_raw_share_sum": float(raw_sum.min()),
                "maximum_raw_share_sum": float(raw_sum.max()),
            }
        )
    pd.DataFrame(cross_boundary_rows).to_csv(
        processed / "cross_boundary_population_audit.csv", index=False
    )

    assignment_audit = pd.concat(
        [
            ca_point_audit.assign(stratification="community_area"),
            ward_point_audit.assign(stratification="ward"),
            police_point_audit.assign(stratification="police_district"),
        ],
        ignore_index=True,
    )
    assignment_audit.to_csv(processed / "point_assignment_audit.csv", index=False)

    version_audit = _validate_boundary_versions(cfg)
    version_audit["geometry_feature_counts"] = observed_geometry_counts
    (processed / "boundary_version_audit.json").write_text(
        json.dumps(version_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return processed / "blocks_with_main_labels.parquet"
