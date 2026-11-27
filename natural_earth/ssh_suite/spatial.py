from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


def distance_weights(lat, lon, path):
    """All unordered pairs, inverse great-circle km; no kNN truncation."""
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    n = len(lat)
    weights = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=(n*(n-1)//2,))
    offset, min_distance = 0, np.inf
    for i in range(n-1):
        a = np.sin((lat[i+1:]-lat[i])/2)**2 + np.cos(lat[i])*np.cos(lat[i+1:])*np.sin((lon[i+1:]-lon[i])/2)**2
        d = 2*6371.0088*np.arcsin(np.sqrt(np.clip(a, 0., 1.)))
        if np.any(d <= 1e-9):
            raise ValueError('Coincident cities: inverse-distance weight undefined; no hidden jitter')
        min_distance = min(min_distance, float(d.min()))
        weights[offset:offset+len(d)] = 1/d
        offset += len(d)
    weights.flush()
    return weights, dict(distance='haversine_great_circle_km', earth_radius_km=6371.0088,
                         min_pair_distance_km=min_distance, unordered_pairs=n*(n-1)//2,
                         weights='inverse_distance_all_pairs', diagonal='excluded',
                         singleton_gamma='0_degenerate_dispersion_extension')


def _kernel(y, codes, weights, counts):
    n, f, g = len(y), codes.shape[0], counts.shape[1]
    numerator = np.zeros((f, g))
    denominator = np.zeros((f, g))
    full_numerator, full_denominator, k = 0., 0., 0
    for i in range(n-1):
        for j in range(i+1, n):
            w = weights[k]
            cross = w*(y[i]-y[j])**2/2
            full_numerator += cross
            full_denominator += w
            for factor in range(f):
                h = codes[factor, i]
                if h == codes[factor, j]:
                    numerator[factor, h] += cross
                    denominator[factor, h] += w
            k += 1
    gamma = full_numerator/full_denominator
    gammas = np.zeros((f, g))
    qs = np.zeros(f)
    for factor in range(f):
        within = 0.
        for h in range(g):
            if denominator[factor, h] > 0:
                gammas[factor, h] = numerator[factor, h]/denominator[factor, h]
            within += counts[factor, h]*gammas[factor, h]
        qs[factor] = 1-within/(n*gamma) if gamma > 0 else 0.
    return qs, gamma, gammas


_compiled = njit(cache=True, nogil=True)(_kernel) if njit else None


def _numpy_kernel(y, codes, weights, counts):
    f, g = counts.shape
    numerator, denominator = np.zeros((f, g)), np.zeros((f, g))
    full_num, full_den, offset = 0., 0., 0
    for i in range(len(y)-1):
        length = len(y)-i-1
        w = weights[offset:offset+length]
        cross = w*(y[i]-y[i+1:])**2/2
        full_num += cross.sum()
        full_den += w.sum()
        for factor in range(f):
            h = codes[factor, i]
            same = codes[factor, i+1:] == h
            numerator[factor, h] += cross[same].sum()
            denominator[factor, h] += w[same].sum()
        offset += length
    gamma = full_num/full_den
    gammas = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator>0)
    qs = 1-(counts*gammas).sum(axis=1)/(len(y)*gamma) if gamma > 0 else np.zeros(f)
    return qs, gamma, gammas


def spatial_values(y, codes, weights):
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    counts = np.stack([np.bincount(row, minlength=int(codes.max())+1) for row in codes])
    kernel = _compiled if _compiled is not None else _numpy_kernel
    return kernel(np.asarray(y, dtype=float), codes, weights, counts.astype(float))


def spatial_permutations(y, codes, weights, b, seed, jobs, checkpoint, resume,
                         scheme='both', allow_slow=False):
    if njit is None and b > 100 and not allow_slow:
        raise ImportError('Full qs permutations require numba. Install requirements_ssh_suite.txt; no silent subsampling.')
    # Compile before threads to prevent concurrent compilation.
    spatial_values(y, codes, weights)
    draws = np.full((b, codes.shape[0]), np.nan)
    checkpoint = Path(checkpoint)
    if resume and checkpoint.exists():
        with np.load(checkpoint) as saved:
            if saved['draws'].shape != draws.shape:
                raise ValueError('qs checkpoint B mismatch')
            draws[:] = saved['draws']
    def one(i):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 913, i]))
        perm_codes = codes[:, rng.permutation(len(y))]
        perm_y = rng.permutation(y) if scheme == 'both' else y
        values, _, _ = spatial_values(perm_y, perm_codes, weights)
        return i, values
    pending = np.flatnonzero(~np.isfinite(draws).all(axis=1))
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        # Bound queued work: interrupting a run should not leave all 10,000
        # submitted tasks waiting for ThreadPoolExecutor shutdown.
        for start in range(0, len(pending), 100):
            for i, values in executor.map(one, pending[start:start+100]):
                draws[i] = values
            temp = checkpoint.with_name(checkpoint.stem+'.tmp.npz')
            np.savez_compressed(temp, draws=draws)
            temp.replace(checkpoint)
            print(f'[qs FD] completed {np.isfinite(draws).all(axis=1).sum()}/{b}', flush=True)
    if not np.isfinite(draws).all():
        raise ValueError('Invalid qs permutations; no draw is discarded')
    return draws
