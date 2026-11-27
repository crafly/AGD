from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import RunConfig


def _pick_field(columns, candidates) -> str:
    lookup = {str(column).lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(f"None of {list(candidates)} found")


def _id_string(series: pd.Series, width: int) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(width)


def build_first_order_block_adjacency(cfg: RunConfig, blocks: pd.DataFrame) -> Path:
    """Build undirected queen contiguity (touching boundary or corner) in block order."""
    import geopandas as gpd

    processed = cfg.path("processed")
    output = processed / "block_adjacency_order1.npz"
    order_path = processed / "block_adjacency_order.csv"
    if output.exists() and order_path.exists():
        old_order = pd.read_csv(order_path, dtype=str)["block_geoid"].tolist()
        if old_order == blocks["block_geoid"].astype(str).tolist():
            return output
    shapes = gpd.read_file(f"zip://{cfg.path('raw') / 'tl_2020_17031_tabblock20.zip'}")
    geoid_field = _pick_field(shapes.columns, ["GEOID20", "GEOID"])
    shapes["block_geoid"] = _id_string(shapes[geoid_field], 15)
    position = pd.Series(np.arange(len(blocks)), index=blocks["block_geoid"].astype(str))
    shapes = shapes[shapes["block_geoid"].isin(position.index)][["block_geoid", "geometry"]].copy()
    if len(shapes) != len(blocks):
        raise ValueError("TIGER geometry does not cover every Chicago block")
    shapes["position"] = shapes["block_geoid"].map(position).astype(np.int64)
    shapes = shapes.sort_values("position").reset_index(drop=True)
    joined = gpd.sjoin(
        shapes[["position", "geometry"]],
        shapes[["position", "geometry"]].rename(columns={"position": "neighbor_position"}),
        how="inner",
        predicate="touches",
    )
    rows = joined["position"].to_numpy(np.int64)
    cols = joined["neighbor_position"].to_numpy(np.int64)
    keep = rows != cols
    matrix = sparse.csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.int8), (rows[keep], cols[keep])),
        shape=(len(blocks), len(blocks)),
    )
    matrix = ((matrix + matrix.T) > 0).astype(np.int8).tocsr()
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    sparse.save_npz(output, matrix)
    blocks[["block_geoid"]].to_csv(order_path, index=False)
    degree = np.diff(matrix.indptr)
    audit = {
        "definition": "queen contiguity: distinct 2020 Census block polygons whose boundaries touch",
        "blocks": int(len(blocks)),
        "undirected_edges": int(matrix.nnz // 2),
        "isolated_blocks": int(np.count_nonzero(degree == 0)),
        "isolated_positive_population_blocks": int(
            np.count_nonzero((degree == 0) & (blocks["total_pop"].to_numpy() > 0))
        ),
        "minimum_degree": int(degree.min()),
        "maximum_degree": int(degree.max()),
    }
    (processed / "block_adjacency_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output


def adjacency_within_order(order1, order: int):
    """Return d(i,j)<=order, excluding the diagonal, as required by SWMI Eq. (2)."""
    if order < 1:
        raise ValueError("neighborhood order must be >= 1")
    base = (order1 > 0).astype(np.int32).tocsr()
    reached = base.astype(bool).astype(np.int32)
    frontier = reached.copy()
    for _ in range(2, order + 1):
        frontier = ((frontier @ base) > 0).astype(np.int32).tocsr()
        reached = ((reached + frontier) > 0).astype(np.int32).tocsr()
    reached.setdiag(0)
    reached.eliminate_zeros()
    return reached
