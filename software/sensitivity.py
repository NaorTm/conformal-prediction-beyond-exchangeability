"""Check the first forecast after predictor 4 returns to its usual scale.

The code uses direct SVD fits and recalculates the detector from raw windows.
Only the data generator, configuration and CSV writer are shared with run.py.
"""
import argparse
from pathlib import Path
import time

from run import BREAKS, CFG, jobs, write_csv
import numpy as np


SCALES = (.01, .05, .10, .25, .50, 1.)
METHODS = ("base", "joint", "guarded")
DURATION = 40
RETURNS = np.asarray(BREAKS) + DURATION  # zero based, one-based times 541 and 1541
WINDOW = CFG.old + CFG.recent
COUNTS = np.arange(WINDOW, RETURNS[-1] // 2 + 1)


def detector(x, y, counts):
    """Compute the rolling Chow statistics by fitting each window directly."""
    idx = 2 * (counts[:, None] - WINDOW + np.arange(WINDOW))
    xx, yy = x[idx], y[idx, None]
    p = x.shape[1]

    def rss(block):
        a, b = xx[:, block], yy[:, block]
        return np.square(a @ (np.linalg.pinv(a) @ b) - b).sum(axis=(1, 2))

    pooled = rss(slice(None))
    split = rss(slice(CFG.old)) + rss(slice(CFG.old, None))
    return np.maximum(pooled - split, 0.) / p / np.maximum(split / (WINDOW - 2*p), 1e-12)


def boundaries(stat):
    cut, peak = 0, CFG.threshold
    for count, value in zip(COUNTS, stat):
        if value <= CFG.threshold:
            peak = CFG.threshold
        elif value > peak:
            peak = value
            cut = 2 * (count - CFG.recent)
        if 2 * count in RETURNS:
            yield cut


def at_return(x, y, t, cut):
    """Predict using only earlier labels. Return metrics in METHODS order."""
    fit, cal = np.arange(0, t, 2), np.arange(1, t, 2)
    root_w = CFG.rho ** ((t - fit) / 2)
    a, b = x[fit] * root_w[:, None], y[fit] * root_w
    # A = U S V'. The columns of U whiten the full design. Restricting
    # U to the recent rows gives the relative information via its SVD.
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    if s[-1] <= s[0] * max(a.shape) * np.finfo(float).eps:
        gamma = 1.
    else:
        r = np.linalg.svd(u[fit >= cut], compute_uv=False)[-1]**2
        gamma = (CFG.floor - r) / (1 - r) if r < CFG.floor else 0.

    rows = []
    for multiplier in (1., 0., gamma):
        scale = np.sqrt(np.where(fit < cut, multiplier, 1.))
        beta = np.linalg.lstsq(a * scale[:, None], b * scale, rcond=None)[0]
        errors = np.abs(y[cal] - x[cal] @ beta)
        weights = CFG.rho ** (t - cal) * np.where(cal < cut, multiplier, 1.)
        order = np.argsort(errors)
        target = (1 - CFG.alpha) * (1 + weights.sum())
        j = np.searchsorted(weights[order].cumsum(), target, side="left")
        if j == len(order):
            raise ArithmeticError("Unbounded interval in sensitivity study.")
        q = errors[order[j]]
        miss = abs(y[t] - x[t] @ beta) - q
        rows.append([float(miss <= 0.), 2*q, 2*q + 2 / CFG.alpha * max(miss, 0.)])
    return rows


def paired_path(x, y):
    """Use the same features and noise from the jumps path for all scales."""
    original = detector(x, y, COUNTS)
    # Only windows overlapping a rescaled block need new regression fits.
    changed = np.zeros(len(COUNTS), dtype=bool)
    for start in BREAKS:
        changed |= (2*COUNTS > start) & (2*(COUNTS-WINDOW) < start + DURATION)
    results = []
    for scale in SCALES:
        xx, yy, values = x.copy(), y.copy(), original.copy()
        if scale != 1:
            # The fourth slope is zero after the first jump and one after
            # the second. Adjust the response to preserve the original noise.
            for start, slope in zip(BREAKS, (0., 1.)):
                block = slice(start, start + DURATION)
                xx[block, 3] *= scale
                yy[block] += slope * (xx[block, 3] - x[block, 3])
            values[changed] = detector(xx, yy, COUNTS[changed])
        results.append([at_return(xx, yy, t, cut)
                        for t, cut in zip(RETURNS, boundaries(values), strict=True)])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    start = time.monotonic()
    paths = []
    for sc, _, x, y in jobs(args.trials, args.seed):
        if sc == "jumps":
            paths.append(paired_path(x, y))
            if len(paths) % 50 == 0:
                print(f"Checked {len(paths)} paths", flush=True)
            if len(paths) == args.trials:
                break
    # [path, scale, event, method, metric]. Average both events before the
    # paired comparison so the simulation path is the independent unit.
    by_path = np.asarray(paths).mean(axis=2)
    rows = []
    for i, scale in enumerate(SCALES):
        for m, method in enumerate(METHODS):
            cov, width, score = by_path[:, i, m].mean(0)
            delta = by_path[:, i, m, 0] - by_path[:, i, METHODS.index("joint"), 0]
            limits = ("", "")
            if len(delta) > 1:
                half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
                limits = (delta.mean() - half, delta.mean() + half)
            n = len(paths) * len(RETURNS)
            rows.append([scale, method, n, round(n*cov), cov, width, score, *limits])
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out / "sensitivity.csv"
    write_csv(dest, ["scale", "method", "events", "hits", "coverage", "width",
                     "score", "low95", "high95"], rows)
    print(f"Saved {dest} after {time.monotonic()-start:.1f} seconds.")


if __name__ == "__main__":
    main()
