"""Generate every numerical result. Only NumPy and Python's standard library."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from conformal import Settings, evaluate, forecast


HERE = Path(__file__).resolve().parent
CFG = Settings()
N = 2000
SIM = ("iid", "jumps", "drift", "noise", "weak")
REAL = ("electricity", "permuted", "bikes")
FLOORS = (.05, .20)
THRESHOLDS = (5., 12.)
METRICS = ("coverage", "width", "score")
BREAKS = (500, 1500)  # zero-based positions of the first changed rows
PAPER = {  # Barber et al. (2023), Appendix F, Table 4
    "split": [(0.902, 3.34), (0.836, 6.04), (0.839, 3.76)],
    "weighted_ls": [(0.915, 3.51), (0.893, 7.09), (0.896, 4.43)],
    "base": [(0.915, 3.56), (0.914, 4.33), (0.914, 3.59)]
}


def design(scenario, x, noise):
    start, middle, end = np.array([[2, 1, 0, 0], [0, -2, -1, 0], [0, 0, 2, 1]])
    if scenario == "iid":
        return x @ start + noise
    if scenario == "drift":
        return np.einsum("ij,ij->i", x, np.linspace(start, end, N)) + noise
    if scenario in ("jumps", "weak"):
        beta = np.repeat([start, middle, end], [500, 1000, 500], axis=0)
        return np.einsum("ij,ij->i", x, beta) + noise
    if scenario == "noise":
        sigma = np.repeat([1., 2.5, 1.], [500, 1000, 500])
        return x @ start + sigma * noise
    raise ValueError(scenario)


def test_one(args):
    scenario, trial, x, y = args
    t, intervals, diag = forecast(x, y, CFG, sensitivity=THRESHOLDS, floors=FLOORS, fixed=True)
    metrics = np.stack([evaluate(bounds, y[t], CFG.alpha) for bounds in intervals.values()])
    if not np.isfinite(metrics).all():
        raise ArithmeticError("Unbounded or undefined interval in benchmark.")
    start, stat = diag["start"], diag["stat"]
    alarm = stat > CFG.threshold
    runs = int(np.count_nonzero(alarm & ~np.r_[False, alarm[:-1]]))
    delays = []
    if scenario in ("jumps", "weak"):
        for b in BREAKS:
            changed = np.flatnonzero((t >= b) & (t < b + 100) & (start > start[t == b][0]))
            delays.append(int(t[changed[0]] - b) if len(changed) else None)
    gamma = diag["retention"]
    extra = [int(np.count_nonzero(gamma)), float(gamma.mean()), int(np.sum(diag["fraction"] < 0))]
    return (scenario, trial, tuple(intervals), metrics, runs, delays, extra)


def jobs(trials, seed):
    # Always draw at least the paper's 200 streams so --trials 2 is a true prefix.
    rng = np.random.RandomState(seed)
    count = max(trials, 200)
    xs = rng.normal(size=(count, N, 4))
    errors = rng.normal(size=(count, N))
    for j in range(trials):
        for scenario in SIM:
            x = xs[j]
            if scenario == "weak":
                # Matched to "jumps" except for transient loss of one predictor.
                x = x.copy()
                for b in BREAKS:
                    x[b:b+40, 3] *= .01
            yield scenario, j, x, design(scenario, x, errors[j])
    elec = np.loadtxt(HERE / "electricity.csv", delimiter=",", skiprows=1)
    if elec.shape != (3444, 5):
        raise ValueError("Expected 3,444 electricity rows.")
    yield "electricity", 0, elec[:, :4], elec[:, 4]
    permuted = np.random.RandomState(98765).permutation(elec)
    yield "permuted", 0, permuted[:, :4], permuted[:, 4]
    # Same-day demand conditional on observed weather. No demand components.
    daily = np.loadtxt(HERE / "bikes.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
    if daily.shape != (731, 4):
        raise ValueError("Expected 731 daily observations.")
    yield "bikes", 0, np.column_stack([np.ones(len(daily)), daily[:, :3]]), daily[:, 3]


def slices(scenario, t):
    yield "all", slice(None)
    if scenario in ("jumps", "noise", "weak"):
        for a, b in [(0, 20), (20, 50), (50, 100), (100, 200), (0, 200),
                     (0, 40), (40, 41), (40, 50)]:
            mask = np.zeros(len(t), dtype=bool)
            for cut in BREAKS:
                mask |= (t >= cut+a) & (t < cut+b)
            yield f"{a+1}-{b}", mask


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for row in rows:
            w.writerow([f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in row])


def summarize(results, output, trials):
    groups, series, alarms = {}, {}, []
    for i, (sc, j, methods, metrics, runs, delays, extra) in enumerate(results, 1):
        if sc not in series:
            series[sc] = np.zeros_like(metrics)
        series[sc] += metrics
        times = np.arange(CFG.burn, CFG.burn + metrics.shape[1])
        for label, mask in slices(sc, times):
            groups.setdefault((sc, label), []).append(metrics[:, mask, :].mean(1))
        alarms.append([sc, j+1, runs, *(delays or ["", ""]), *extra])
        if i % 40 == 0 or i == 4:
            print(f"Finished {i}/{len(SIM)*trials+len(REAL)} paths", flush=True)

    means, paired, detail, comparison, timeline, vs_joint = [], [], [], [], [], []
    for (sc, period), paths in groups.items():
        a = np.stack(paths)
        summary = a.mean(0)
        for k, method in enumerate(methods):
            row = [sc, period, method, len(a), *summary[k]]
            means.append(row)
            if period == "all":
                print(f"{sc:12} {method:13} {row[4]:.4f}  {row[5]:.4f}  {row[6]:.4f}")
                if method in PAPER and sc in SIM[:3]:
                    ref = PAPER[method][SIM.index(sc)]
                    comparison.append([sc, method, *ref, *summary[k, :2], *(summary[k, :2] - ref)])
            for j, values in enumerate(a[:, k, :]):
                detail.append([sc, period, method, j+1, *values])
            if len(a) > 1 and method != "base":
                delta = a[:, k, :] - a[:, methods.index("base"), :]
                avg = delta.mean(0)
                half = 1.96 * delta.std(0, ddof=1) / np.sqrt(len(a))
                for m, metric in enumerate(METRICS):
                    paired.append([sc, period, method, metric, avg[m], avg[m]-half[m], avg[m]+half[m]])
        if len(a) > 1:
            for ref in ("joint", "fixed"):
                dif = a[:, methods.index("guarded"), :] - a[:, methods.index(ref), :]
                avg = dif.mean(axis=0)
                half = 1.96*dif.std(axis=0, ddof=1)/np.sqrt(len(a))
                for m, metric in enumerate(METRICS):
                    vs_joint.append([sc, period, ref, metric, avg[m], avg[m]-half[m], avg[m]+half[m]])
    for sc, sums in series.items():
        vals = sums / (trials if sc in SIM else 1)
        for k, method in enumerate(methods):
            for h, row in enumerate(vals[k]):
                timeline.append([sc, method, CFG.burn+1+h, *row])
    key = ["scenario", "period", "method"]
    write_csv(output / "summary.csv", [*key, "paths", *METRICS], means)
    write_csv(output / "by_path.csv", [*key, "path", *METRICS], detail)
    write_csv(output / "paired.csv", [*key, "metric", "difference", "low95", "high95"], paired)
    write_csv(output / "series.csv", ["scenario", "method", "time", *METRICS], timeline)
    write_csv(output / "alarms.csv", ["scenario", "path", "runs", "delay1", "delay2",
              "protected_steps", "mean_retention", "singular_steps"], alarms)
    write_csv(output / "contrast.csv", ["scenario", "period", "reference", "metric",
              "difference", "low95", "high95"], vs_joint)
    write_csv(output / "table4.csv", ["scenario", "method", "paper_coverage", "paper_width",
              "coverage", "width", "coverage_delta", "width_delta"], comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if min(args.trials, args.workers) < 1:
        parser.error("trials and workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tasks = jobs(args.trials, args.seed)
    if args.workers == 1:
        summarize(map(test_one, tasks), args.out, args.trials)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            summarize(pool.map(test_one, tasks), args.out, args.trials)
    (args.out / "settings.txt").write_text(
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}\n"
        f"trials={args.trials}, seed={args.seed}, permutation_seed=98765\n"
        f"{CFG}\nSensitivity thresholds={THRESHOLDS}\nFloors={FLOORS}\n", encoding="utf8")
    print(f"Saved to {args.out} after {time.monotonic()-start:.1f} seconds.")


if __name__ == "__main__":
    main()
