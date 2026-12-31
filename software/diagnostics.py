"""Read experiment CSVs and reconstruct the report's event and tail summaries."""
import csv
from pathlib import Path
import sys
import numpy as np


def records(folder, name):
    with (Path(folder) / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


class Results:
    def __init__(self, folder):
        self.mean = {(r["scenario"], r["method"], r["period"]):
                     np.array([float(r[k]) for k in ("coverage", "width", "score")])
                     for r in records(folder, "summary")}
        self.delta = {(r["scenario"], r["method"], r["period"], r["metric"]):
                      tuple(float(r[k]) for k in ("difference", "low95", "high95"))
                      for r in records(folder, "paired")}
        self.contrast = {(r["scenario"], r["reference"], r["period"], r["metric"]):
                         tuple(float(r[k]) for k in ("difference", "low95", "high95"))
                         for r in records(folder, "contrast")}
        self.alarms = list(records(folder, "alarms"))
        self.replication = list(records(folder, "table4"))
        self.series = {}
        for r in records(folder, "series"):
            if r["method"] in ("base", "joint", "split", "guarded", "fixed"):
                key = (r["scenario"], r["method"])
                self.series.setdefault(key, []).append([float(r[k]) for k in
                                                        ("time", "coverage", "width", "score")])
        self.series = {k: np.asarray(v) for k, v in self.series.items()}

    def get(self, sc, method, period="all"):
        return self.mean[sc, method, period]

    def events(self, method, step=10, length=200, scenario="jumps"):
        """Bin after each break, then pool the two breaks with equal weight."""
        series = self.series[scenario, method]
        blocks = []
        for b in [500, 1500]:
            keep = (series[:, 0] > b) & (series[:, 0] <= b + length)
            blocks.append(series[keep, 1:].reshape(-1, step, 3).mean(axis=1))
        return np.mean(blocks, axis=0)

    def electricity(self):
        joint = self.series["electricity", "joint"]
        base = self.series["electricity", "base"]
        assert np.array_equal(joint[:, 0], base[:, 0])
        diff = joint[:, 3] - base[:, 3]
        ix = np.argsort(-diff)[:5]
        return ix, diff[ix].sum()/diff.sum(), np.column_stack(
            [joint[ix, 0], base[ix, 3], joint[ix, 3], diff[ix]])

    def detect(self, sc):
        counts = [int(r["runs"]) for r in self.alarms if r["scenario"] == sc]
        return sum(c > 0 for c in counts), len(counts), sum(counts)

    def delays(self):
        return np.array([int(r[k]) for r in self.alarms if r["scenario"] == "jumps"
                         for k in ["delay1", "delay2"] if r[k] != ""])


def main(folder):
    res = Results(folder)
    for sc in ["iid", "jumps", "drift", "noise", "weak", "electricity", "permuted", "bikes"]:
        print(sc, "paths with alarms / paths / runs", res.detect(sc))
    delays = res.delays()
    print("Revised cuts within 100 steps:", len(delays))
    if len(delays):
        print("Delay quartiles:", np.percentile(delays, [25, 50, 75]))
    print("Score penalty on electricity, five largest joint - base differences")
    _, fraction, rows = res.electricity()
    print("time, base, joint, difference")
    print(rows)
    print(f"Fraction of total net increase: {fraction:.2%}")
    print("Pooled blocks after a change, 10 times each (coverage, width, score)")
    for method in ["base", "joint", "guarded"]:
        print(method, res.events(method))
    print("Same-target comparisons. Columns are coverage, width and interval score.")
    for sc, period in [("weak", "41-41"), ("weak", "41-50"), ("jumps", "all"),
                       ("electricity", "all"), ("bikes", "all")]:
        print(sc, period)
        for m in ["base", "joint", "fixed", "guarded_0.05", "guarded", "guarded_0.2"]:
            print(f"  {m:15}", res.get(sc, m, period))
        if (sc, "joint", period, "score") in res.contrast:
            print("  Guarded - joint score, with paired 95% interval",
                  res.contrast[sc, "joint", period, "score"])
    for sc in ("jumps", "weak", "electricity", "bikes"):
        rows = [r for r in res.alarms if r["scenario"] == sc]
        count = sum(int(r["protected_steps"]) for r in rows)
        print(sc, "protected steps", count, "out of", len(rows)*len(res.series[sc, "base"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results"))
