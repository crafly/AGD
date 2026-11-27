from __future__ import annotations

import numpy as np
from numba import njit

from .baselines import spatial_baselines_from_components


@njit(cache=True)
def _resident_components_csr(counts, codes, indptr, indices, n_strata):
    """Exact resident-neighborhood counts in O((blocks + edges)*categories).

    The kernel is an implementation optimization only. It evaluates the same local
    tables as baselines._resident_spatial_components and is cross-checked in tests.
    """
    n_blocks, n_categories = counts.shape
    populations = np.zeros(n_blocks, dtype=np.int64)
    local_positive = np.zeros(n_blocks, dtype=np.int64)
    same_joint = np.zeros((n_blocks, n_categories), dtype=np.int64)
    neighbor_denominator = np.zeros(n_blocks, dtype=np.int64)
    local = np.zeros((n_strata, n_categories), dtype=np.int64)
    touched = np.empty(n_strata, dtype=np.int64)
    marked = np.zeros(n_strata, dtype=np.uint8)
    for block in range(n_blocks):
        pop = 0
        for category in range(n_categories):
            pop += counts[block, category]
        populations[block] = pop

    for focal in range(n_blocks):
        touched_count = 0
        # The focal block is C(x)'s self component.
        source = focal
        stratum = codes[source]
        marked[stratum] = 1
        touched[touched_count] = stratum
        touched_count += 1
        for category in range(n_categories):
            local[stratum, category] += counts[source, category]
        local_size = populations[source]

        for edge_position in range(indptr[focal], indptr[focal + 1]):
            source = indices[edge_position]
            stratum = codes[source]
            if marked[stratum] == 0:
                marked[stratum] = 1
                touched[touched_count] = stratum
                touched_count += 1
            for category in range(n_categories):
                local[stratum, category] += counts[source, category]
            local_size += populations[source]

        positive_size = 0
        for touched_position in range(touched_count):
            stratum = touched[touched_position]
            nonzero_categories = 0
            stratum_size = 0
            for category in range(n_categories):
                value = local[stratum, category]
                stratum_size += value
                if value > 0:
                    nonzero_categories += 1
            if nonzero_categories == 1:
                positive_size += stratum_size

        focal_stratum = codes[focal]
        for category in range(n_categories):
            value = local[focal_stratum, category] - 1
            same_joint[focal, category] = value if value > 0 else 0
        local_positive[focal] = positive_size
        neighbor_denominator[focal] = local_size - 1

        for touched_position in range(touched_count):
            stratum = touched[touched_position]
            for category in range(n_categories):
                local[stratum, category] = 0
            marked[stratum] = 0
    return populations, local_positive, same_joint, neighbor_denominator


def spatial_baselines_resident_block_fast(block_counts, stratum_codes, adjacency):
    """Numba-accelerated, formula-identical SRS-GD and SWMI calculation."""
    counts = np.ascontiguousarray(block_counts, dtype=np.int64)
    codes = np.ascontiguousarray(stratum_codes, dtype=np.int64)
    csr = adjacency.tocsr()
    populations, local_positive, same_joint, denominator = _resident_components_csr(
        counts,
        codes,
        np.ascontiguousarray(csr.indptr, dtype=np.int64),
        np.ascontiguousarray(csr.indices, dtype=np.int64),
        int(codes.max()) + 1,
    )
    return spatial_baselines_from_components(
        counts, codes, populations, local_positive, same_joint, denominator
    )
