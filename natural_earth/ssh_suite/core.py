from __future__ import annotations

import numpy as np

METRICS = ('SSH_mean', 'SSH_median', 'q', 'SSH_CV', 'SSH_IQR')
RAW = ('C_mean', 'C_median', 'q', 'C_CV', 'C_IQR')
FACTORS = ('CONTINENT', 'REGION_WB', 'INCOME_GRP', 'ECONOMY')


def encode(labels):
    levels, codes = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
    return codes.astype(np.int64), levels


def describe(y):
    y = np.asarray(y, dtype=np.float64)
    if not y.size or not np.isfinite(y).all():
        raise ValueError('Target must be finite and nonempty')
    q1, median, q3 = np.quantile(y, [.25, .5, .75], method='linear')
    mean, std = float(y.mean()), float(y.std(ddof=0))
    tol = 32 * np.finfo(float).eps * max(1., float(np.max(np.abs(y))))
    return dict(n=len(y), mean=mean, median=float(median), std_ddof0=std,
                variance_ddof0=std**2, cv=std / abs(mean) if abs(mean) > tol else np.nan,
                q1=float(q1), q3=float(q3), iqr=float(q3-q1),
                min=float(y.min()), max=float(y.max()))


def calculate(y, codes):
    """AD-GD equations (1), (3)-(7), (12), (14)-(15); positive POP_MAX."""
    y = np.asarray(y, dtype=np.float64)
    codes = np.asarray(codes, dtype=np.int64)
    if len(codes) != len(y) or not len(y) or not np.isfinite(y).all():
        raise ValueError('Invalid target/labels')
    if np.any(codes < 0):
        raise ValueError('Negative label code')
    total = describe(y)
    counts_all = np.bincount(codes).astype(float)
    present = np.flatnonzero(counts_all)
    counts = counts_all[present]
    z = y - total['mean']
    means_z = np.bincount(codes, weights=z)[present] / counts
    means = total['mean'] + means_z
    variances = np.maximum(np.bincount(codes, weights=z*z)[present] / counts - means_z**2, 0.)
    tol = 32 * np.finfo(float).eps * max(1., float(np.max(np.abs(y))))
    if abs(total['mean']) <= tol or np.any(np.abs(means) <= tol):
        raise ValueError('CV requires nonzero, non-negligible overall and stratum means')
    cvs = np.sqrt(variances) / np.abs(means)
    medians, iqrs = [], []
    for code in present:
        q1, median, q3 = np.quantile(y[codes == code], [.25, .5, .75], method='linear')
        medians.append(median)
        iqrs.append(q3-q1)
    weights = counts / len(y)
    cmean = float(weights @ np.abs(means - total['mean']))
    cmedian = float(weights @ np.abs(np.asarray(medians) - total['median']))
    ccv = float(weights @ np.abs(cvs - total['cv']))
    ciqr = float(weights @ np.abs(np.asarray(iqrs) - total['iqr']))
    wvar = float(weights @ variances)
    value_range = total['max'] - total['min']
    if value_range == 0:
        q = sm = st = si = 0.
    else:
        q = 1. - wvar / total['variance_ddof0']
        if not -1e-10 <= q <= 1+1e-10:
            raise ArithmeticError('Variance decomposition failed')
        q = float(np.clip(q, 0., 1.))
        sm = cmean / max(total['max']-total['mean'], total['mean']-total['min'])
        st = cmedian / max(total['max']-total['median'], total['median']-total['min'])
        si = ciqr / value_range
    raw = dict(C_mean=cmean, C_median=cmedian, q=q, C_CV=ccv, C_IQR=ciqr,
               weighted_within_variance=wvar, overall_variance=total['variance_ddof0'])
    indices = dict(SSH_mean=sm, SSH_median=st, q=q,
                   SSH_CV=float(2/np.pi*np.arctan(ccv)), SSH_IQR=si)
    return raw, indices


def interaction_type(s1, s2, joint, tol=1e-12):
    low, high, total = min(s1, s2), max(s1, s2), s1+s2
    if joint < low-tol:
        return 'NW'
    if abs(joint-low) <= tol or abs(joint-high) <= tol:
        return 'SFE'
    if joint < high-tol:
        return 'UW'
    if abs(joint-total) <= tol:
        return 'IND'
    return 'BE' if joint < total-tol else 'NE'


def support(kind, minimum_ci, maximum_ci, sum_ci):
    if kind == 'NW':
        return bool(minimum_ci[1] < 0)
    if kind == 'UW':
        return bool(minimum_ci[0] > 0 and maximum_ci[1] < 0)
    if kind == 'BE':
        return bool(maximum_ci[0] > 0 and sum_ci[1] < 0)
    if kind == 'NE':
        return bool(sum_ci[0] > 0)
    # An interval containing zero does NOT establish exact equality.
    return None


def ci_conventions(alpha):
    if not 0 < alpha < .5:
        raise ValueError('alpha must be between 0 and 0.5')
    return {'paper_literal': (alpha, 1-alpha),
            'two_sided_95': (alpha/2, 1-alpha/2)}


def p_add_one(draws, observed):
    draws = np.asarray(draws, dtype=float)
    if not np.isfinite(draws).all() or not np.isfinite(observed):
        raise ValueError('Do not discard invalid permutation draws')
    exceed = int(np.count_nonzero(draws >= observed))
    return exceed, (1+exceed)/(1+len(draws))
