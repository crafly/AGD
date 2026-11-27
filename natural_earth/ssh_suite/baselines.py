from __future__ import annotations

import numpy as np


def histogram_bins(y, bins=6):
    """Match pd.cut(y, integer_bins): equal width on RAW population values."""
    y = np.asarray(y, dtype=float)
    if bins < 2 or not len(y) or not np.isfinite(y).all():
        raise ValueError('At least two bins and finite nonempty data required')
    if y.max() == y.min():
        adjustment=.001*abs(float(y[0])) if y[0] != 0 else .001
        edges=np.linspace(y[0]-adjustment,y[0]+adjustment,bins+1)
    else:
        edges = np.linspace(y.min(), y.max(), bins+1)
        # pd.cut default right=True; first endpoint extends 0.1% of range.
        edges[0] -= (y.max()-y.min())*.001
    codes = np.searchsorted(edges, y, side='left')-1
    if (codes < 0).any() or (codes >= bins).any():
        raise ValueError('Histogram endpoint error')
    return codes.astype(np.int64), edges


def information(codes, y_bins, bins):
    """2023 Eq.(2); 2026 Eq.(2) and author 6-bin, bit-KL implementation."""
    codes = np.asarray(codes, dtype=np.int64)
    cells = np.bincount(codes*bins+y_bins, minlength=(codes.max()+1)*bins)
    cells = cells.reshape(-1, bins).astype(float)
    counts = cells.sum(axis=1)
    present = counts > 0
    cells, counts = cells[present], counts[present]
    weights = counts / len(codes)
    pooled = cells.sum(axis=0) / len(codes)
    conditional = cells/counts[:, None]
    mask = conditional > 0
    # A pooled-zero cell cannot have positive conditional mass; no pseudocount.
    ratios = np.ones_like(conditional)
    np.divide(conditional, pooled[None, :], out=ratios, where=pooled[None, :] > 0)
    terms = np.zeros_like(conditional)
    terms[mask] = conditional[mask]*np.log(ratios[mask])
    kl_nats = terms.sum(axis=1)
    if (kl_nats < -1e-12).any():
        raise ArithmeticError('Negative KL')
    kl_nats = np.maximum(kl_nats, 0.)
    kl_bits = kl_nats/np.log(2.)
    entropy_bits = float(-np.sum(weights*np.log2(weights)))
    if entropy_bits == 0:
        raise ValueError('BC undefined for single-stratum H(s)=0; not invented as infinity')
    rc2023 = float(weights @ (2/np.pi*np.arctan(kl_nats)))
    rc2026 = float(weights @ (2/np.pi*np.arctan(kl_bits)))
    native = dict(RC_2023=rc2023, RC_2026_bits=rc2026, BC_2026=rc2026/entropy_bits,
                  BC_2026_nats_control=rc2023/entropy_bits)
    raw = dict(KL_weighted_nats=float(weights@kl_nats),
               KL_weighted_bits=float(weights@kl_bits), H_s_bits=entropy_bits,
               occupied_population_bins=int(np.count_nonzero(pooled)))
    return native, raw, dict(counts=counts, weights=weights,
                             KL_nats=kl_nats, KL_bits=kl_bits)
