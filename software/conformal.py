"""Weighted split conformal regression for a stream with a fixed odd/even split.

Indices in code are zero based. Row 0 is time 1, hence a fitting row.
Every forecast at row t uses labels from rows strictly before t.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Settings:
    alpha: float = 0.10
    rho: float = 0.99
    burn: int = 100
    old: int = 52
    recent: int = 12
    threshold: float = 8.0
    floor: float = 0.10


def weighted_cutoff(scores, weights, alpha=0.10):
    """Smallest weighted quantile, with one additional unit at +infinity.

    Accepts a vector or equal-length rows. Includes equality, never interpolates.
    """
    scores, weights = np.broadcast_arrays(np.asarray(scores, dtype=float),
                                          np.asarray(weights, dtype=float))
    if scores.ndim not in (1, 2) or not 0 < alpha < 1:
        raise ValueError("Pass a vector or matrix and 0 < alpha < 1.")
    if not np.isfinite(scores).all() or not np.isfinite(weights).all():
        raise ValueError("Scores and weights must be finite.")
    if np.any((weights < 0) | (weights > 1)):
        raise ValueError("Each weight must be in [0, 1].")
    if scores.shape[-1] == 0:
        return np.full(scores.shape[:-1], np.inf)
    order = scores.argsort(axis=-1)
    return _quantile(np.take_along_axis(scores, order, axis=-1), order, weights, alpha)


def _quantile(sorted_scores, order, weights, alpha):
    # Normalize implicitly. The test weight is 1, even after a restart.
    mass = np.take_along_axis(weights, order, axis=-1).cumsum(axis=-1)
    target = (1.0 - alpha) * (mass[..., -1:] + 1.0)
    index = (mass < target).sum(axis=-1, keepdims=True)
    padded = np.concatenate([sorted_scores, np.full_like(target, np.inf)], axis=-1)
    return np.take_along_axis(padded, index, axis=-1)[..., 0]


def _moments(x, y, decay=1.0):
    """Prefix sums of [X,y]' W [X,y]. A common factor cancels in regression."""
    data = np.column_stack([x, y])
    # Consecutive fitting rows are two clock ticks apart.
    weight = decay ** (2 * np.arange(len(x) - 1, -1, -1, dtype=float))
    if weight[0] == 0:
        raise ValueError("Sequence too long for the chosen decay and float64.")
    prod = np.einsum("ni,nj,n->nij", data, data, weight)
    return np.concatenate([np.zeros_like(prod[:1]), prod.cumsum(axis=0)])


def _solve(cross):
    gram, rhs = cross[:, :-1, :-1], cross[:, :-1, -1:]
    try:
        return np.linalg.solve(gram, rhs)[..., 0]
    except np.linalg.LinAlgError:
        # A singular future row must never switch an earlier problem to a
        # different solver. Isolate each failed system before using a pseudoinverse.
        if len(cross) > 1:
            half = len(cross)//2
            return np.concatenate((_solve(cross[:half]), _solve(cross[half:])))
        return (np.linalg.pinv(gram, hermitian=True) @ rhs)[..., 0]


def _rss(prefix, start, end):
    cross = prefix[end] - prefix[start]
    beta = _solve(cross)
    return np.maximum(cross[:, -1, -1] -
                      np.einsum("ij,ij->i", cross[:, :-1, -1], beta), 0.0)


def change_statistics(x_fit, y_fit, cfg=Settings()):
    """Rolling Chow-type statistic on proper training rows only.

    Output at j depends only on the first j fit rows. The first complete window
    contains cfg.old + cfg.recent observations. An all-zero loss gives zero.
    """
    n, p = x_fit.shape
    if min(cfg.old, cfg.recent) <= p:
        raise ValueError("Each detection window needs more rows than coefficients.")
    window = cfg.old + cfg.recent
    j = np.arange(window, n + 1)
    stat = np.zeros(n + 1)
    if not j.size:
        return stat
    prefix = _moments(x_fit, y_fit)
    left, boundary = j - window, j - cfg.recent
    pooled = _rss(prefix, left, j)
    separate = _rss(prefix, left, boundary) + _rss(prefix, boundary, j)
    gain = np.maximum(pooled - separate, 0.0)
    stat[j] = (gain / p) / np.maximum(separate / (window - 2*p), 1e-12)
    return stat


def restart_path(statistics, recent, threshold):
    """Keep the boundary at the largest statistic seen in the latest alarm run.

    No look-ahead. As a run continues, a new high can move the boundary
    forward. A subthreshold value closes the run but retains its chosen cut.
    """
    cuts = np.zeros(len(statistics), dtype=int)
    cut = 0
    peak = threshold
    for j, value in enumerate(statistics):
        if value <= threshold:
            peak = threshold
        elif value > peak:
            peak = value
            cut = j - recent
        cuts[j] = cut
    return cuts


def weakest_fraction(full, recent):
    """Smallest retained fraction of weighted design information, per forecast.

    Accept two batches of feature Gram matrices G and H with 0 <= H <= G.
    Cholesky whitening reduces the generalized eigenproblem to a symmetric one.
    A negative value flags a singular full design for a conservative fallback.
    """
    if not len(full):
        return np.empty(0)
    try:
        factor = np.linalg.cholesky(full)
    except np.linalg.LinAlgError:
        if len(full) == 1:
            return np.array([-1.])
        half = len(full)//2
        return np.r_[weakest_fraction(full[:half], recent[:half]),
                     weakest_fraction(full[half:], recent[half:])]
    z = np.linalg.solve(factor, recent)
    white = np.linalg.solve(factor, z.swapaxes(-1, -2))
    r = np.linalg.eigvalsh((white + white.swapaxes(-1, -2))/2)[:, 0]
    return np.clip(r, 0., 1.)


def old_weight(fraction, floor):
    """Minimum common multiplier on older rows. A singular full fit uses all rows."""
    if not 0 <= floor <= 1:
        raise ValueError("The information floor must be between zero and one.")
    r = np.asarray(fraction, float)
    if floor == 0:
        return np.zeros_like(r)
    if floor == 1:
        return np.ones_like(r)
    multiplier = np.zeros_like(r)
    np.divide(floor-r, 1-r, out=multiplier, where=r < floor)
    return np.where(r < 0, 1., multiplier)


def forecast(x, y, cfg=Settings(), *, sensitivity=(), floors=(), fixed=False, batch_size=96):
    """All past-only predictions, batched over forecast times for speed.

    Returns (zero-based times, method -> [lower, upper] rows, diagnostics).
    "guarded" uses the primary information floor. Optional floors are sensitivity
    runs. fixed=True adds an ablation retaining a constant fraction of old mass.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite X[n,p] and y[n].")
    if not (0 < cfg.alpha < 1 and 0 < cfg.rho <= 1 and 2*x.shape[1] <= cfg.burn < len(x)):
        raise ValueError("Invalid miscoverage, decay factor, or burn-in.")
    if batch_size < 1 or min((cfg.threshold, *sensitivity)) <= 0:
        raise ValueError("Use a positive block size and positive thresholds.")
    times = np.arange(cfg.burn, len(y))
    fit_n, cal_n = (times + 1) // 2, times // 2
    xf, yf = x[::2], y[::2]
    xc, yc = x[1::2], y[1::2]
    stat = change_statistics(xf, yf, cfg)
    starts = restart_path(stat, cfg.recent, cfg.threshold)[fit_n]
    ordinary = _moments(xf, yf)
    weighted = _moments(xf, yf, cfg.rho)
    # At time t, the t-th response is absent from the two prefixes below.
    # Beta includes only indices [start, fit_n) in the odd stream.
    def estimate(rows, prefix, start):
        return _solve(prefix[fit_n[rows]] - prefix[start])

    def intervals(rows, beta, calibrations):
        """Reuse a sort when only the calibration rule changes."""
        results = [np.empty((len(rows), 2)) for _ in calibrations]
        for pos in range(0, len(rows), batch_size):
            part = slice(pos, pos + batch_size)
            r = rows[part]
            m = cal_n[r].max()
            idx = np.arange(m)
            past = idx < cal_n[r, None]
            scores = np.abs(beta[part] @ xc[:m].T - yc[:m])
            # Inactive columns pad shorter histories. They have zero mass.
            scores[~past] = np.inf
            order = scores.argsort(axis=1)
            sorted_scores = np.take_along_axis(scores, order, axis=1)
            ages = np.maximum(times[r, None] - (2*idx + 1), 0)
            recency = np.where(past, cfg.rho ** ages, 0.0)
            center = np.einsum("ij,ij->i", x[times[r]], beta[part])
            for out, rule in zip(results, calibrations):
                if isinstance(rule, str):
                    weights = past.astype(float) if rule == "equal" else recency
                else:
                    cut, multiplier = rule if isinstance(rule, tuple) else (rule, None)
                    keep = idx >= cut[r, None]
                    if multiplier is None:
                        weights = recency * keep
                    else:
                        weights = recency * np.where(keep, 1., multiplier[r, None])
                q = _quantile(sorted_scores, order, weights, cfg.alpha)
                out[part, 0], out[part, 1] = center - q, center + q
        return results

    predictions = {}
    all_rows = np.arange(len(times))
    ls = estimate(all_rows, ordinary, 0)
    predictions["split"], predictions["weighted_ls"] = intervals(
        all_rows, ls, ["equal", "decay"])
    wls = estimate(all_rows, weighted, 0)
    predictions["base"], predictions["cal_only"] = intervals(
        all_rows, wls, ["decay", starts])
    for name in ("fit_only", "joint"):
        predictions[name] = predictions["base"].copy()
    active = np.flatnonzero(starts)
    refit = estimate(active, weighted, starts[active])
    predictions["fit_only"][active], predictions["joint"][active] = intervals(
        active, refit, ["decay", starts])

    for threshold in sensitivity:
        alt = restart_path(stat, cfg.recent, threshold)[fit_n]
        changed = np.flatnonzero(alt != starts)
        bounds = predictions["joint"].copy()
        refit = estimate(changed, weighted, alt[changed])
        bounds[changed] = intervals(changed, refit, [alt])[0]
        predictions[f"joint_{threshold:g}"] = bounds
    # Compare only designs on previous odd rows. Use the very same historical
    # multiplier for the normal equations and for even-row conformal scores.
    ratio = np.ones(len(times))
    full = weighted[fit_n[active], :-1, :-1]
    recent = full - weighted[starts[active], :-1, :-1]
    ratio[active] = weakest_fraction(full, recent)

    def protected(multiplier):
        use_full = (multiplier == 1)
        changed = np.flatnonzero((starts > 0) & (multiplier > 0) & ~use_full)
        bounds = predictions["joint"].copy()
        bounds[use_full] = predictions["base"][use_full]
        if len(changed):
            cross = weighted[fit_n[changed]] - (
                1. - multiplier[changed, None, None]) * weighted[starts[changed]]
            bounds[changed] = intervals(changed, _solve(cross), [(starts, multiplier)])[0]
        return bounds

    retain = old_weight(ratio, cfg.floor)
    predictions["guarded"] = protected(retain)
    for floor in floors:
        predictions[f"guarded_{floor:g}"] = protected(old_weight(ratio, floor))
    if fixed:
        predictions["fixed"] = protected(np.full(len(times), cfg.floor))
    return times, predictions, {"start": 2*starts, "stat": stat[fit_n],
                                "fraction": ratio, "retention": retain}


def evaluate(interval, truth, alpha=0.10):
    """Columns are inclusion, width, and central interval score (smaller is better)."""
    lo, hi = interval.T
    width = hi - lo
    miss = np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0)
    return np.column_stack([(lo <= truth) & (truth <= hi), width,
                            width + (2 / alpha) * miss])
