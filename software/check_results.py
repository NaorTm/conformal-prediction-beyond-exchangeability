"""Check saved result files and compare an independent run with the reference."""
import argparse
from pathlib import Path
import numpy as np
from diagnostics import records, Results
from run import PAPER, REAL, SIM, CFG, slices

REF = Path(__file__).resolve().with_name("results")
KEYS = ("coverage", "width", "score")


def check(folder):
    groups = {}
    by_path = {}
    for r in records(folder, "by_path"):
        key = r["scenario"], r["period"], r["method"]
        seq = groups.setdefault(key, [])
        assert int(r["path"]) == len(seq)+1, ("Nonsequential paths", key)
        seq.append([float(r[m]) for m in KEYS])
        by_path[(*key, int(r["path"]))] = seq[-1]
    nr = len(groups[("iid", "all", "base")])
    sizes = {"bikes": 631, "electricity": 3344, "permuted": 3344}
    expected = set()
    methods = ("split", "weighted_ls", "base", "cal_only", "fit_only", "joint",
               "joint_5", "joint_12", "guarded", "guarded_0.05", "guarded_0.2", "fixed")
    for sc in (*SIM, *REAL):
        times = np.arange(CFG.burn, CFG.burn+sizes.get(sc, 1900))
        for period, mask in slices(sc, times):
            expected.update((sc, period, m) for m in methods)
    assert nr > 0 and set(groups) == expected, "Missing or unexpected experiment rows"
    data = Results(folder)
    assert len(data.mean) == len(groups)
    for key, rows in groups.items():
        sc, label, method = key
        assert len(rows) == (1 if sc in REAL else nr)
        assert np.isfinite(rows).all()
        assert np.all((np.array(rows)[:, 0] >= 0) & (np.array(rows)[:, 0] <= 1))
        np.testing.assert_allclose(data.mean[sc, method, label], np.mean(rows, axis=0),
                                   rtol=1e-7, atol=1e-8, err_msg=str(key))
        if label == "all" and (sc, method) in data.series:
            timed = data.series[sc, method]
            assert len(timed) == sizes.get(sc, 1900)
            np.testing.assert_array_equal(timed[:, 0], np.arange(101, len(timed)+101))
            np.testing.assert_allclose(timed[:, 1:].mean(0), np.mean(rows, axis=0), rtol=1e-7)
        if len(rows) > 1 and method != "base":
            dif = np.array(rows) - np.array(groups[(sc, label, "base")])
            avg = dif.mean(0)
            h = 1.96 * dif.std(0, ddof=1) / np.sqrt(len(dif))
            for j, metric in enumerate(KEYS):
                np.testing.assert_allclose(data.delta[sc, method, label, metric],
                                           [avg[j], avg[j]-h[j], avg[j]+h[j]],
                                           rtol=1e-6, atol=2e-8)
        if len(rows) > 1 and method == "guarded":
            for ref in ("joint", "fixed"):
                dif = np.array(rows) - np.array(groups[(sc, label, ref)])
                avg = dif.mean(0)
                h = 1.96*dif.std(0, ddof=1)/np.sqrt(len(dif))
                for j, metric in enumerate(KEYS):
                    np.testing.assert_allclose(data.contrast[sc, ref, label, metric],
                                               [avg[j], avg[j]-h[j], avg[j]+h[j]],
                                               rtol=1.e-6, atol=2.e-8)
    assert len(data.replication) == 9
    for r in data.replication:
        sc, m = r["scenario"], r["method"]
        ref = PAPER[m][SIM.index(sc)]
        np.testing.assert_allclose([float(r["paper_"+key]) for key in KEYS[:2]], ref)
        np.testing.assert_allclose([float(r[key+"_delta"]) for key in KEYS[:2]],
                                   data.get(sc, m)[:2]-ref, atol=1.e-8)
    for (sc, m), series in data.series.items():
        for label, mask in slices(sc, series[:, 0]-1):
            np.testing.assert_allclose(series[mask, 1:].mean(axis=0),
                                       data.get(sc, m, label), rtol=1e-7, atol=1e-8)
    assert len(data.alarms) == nr*len(SIM)+len(REAL)
    for row in data.alarms:
        assert 0 <= int(row["protected_steps"]) <= sizes.get(row["scenario"], 1900)
        assert 0 <= float(row["mean_retention"]) <= 1
        assert int(row["singular_steps"]) == 0, "Reference design should be full rank."
    # Two scales are exactly the original and stressed designs. Check the
    # independent SVD program against the full rolling implementation.
    if (folder / "sensitivity.csv").exists():
        from sensitivity import SCALES, METHODS
        sweep = list(records(folder, "sensitivity"))
        assert len(sweep) == len(SCALES)*len(METHODS)
        assert {(float(r["scale"]), r["method"]) for r in sweep} == {
            (s, m) for s in SCALES for m in METHODS}
        for r in sweep:
            n, hits = int(r["events"]), int(r["hits"])
            assert n == 2*nr and 0 <= hits <= n
            assert np.isclose(hits/n, float(r["coverage"]))
            sc = {1.: "jumps", .01: "weak"}.get(float(r["scale"]))
            if sc is None:
                continue
            m = r["method"]
            np.testing.assert_allclose([float(r[k]) for k in KEYS],
                                       data.get(sc, m, "41-41"), rtol=1.e-6, atol=1.e-7)
            if m == "guarded" and nr > 1:
                np.testing.assert_allclose([float(r["low95"]), float(r["high95"])],
                                           data.contrast[sc, "joint", "41-41", "coverage"][1:],
                                           rtol=1.e-6, atol=1.e-7)
        print("Six predictor scales verified, including both independent SVD cross-checks.")
    print(f"{len(groups)} groups and {len(by_path)} path summaries verified.")
    return by_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=REF)
    folder = parser.parse_args().folder.resolve()
    observed = check(folder)
    if folder != REF:
        expected = check(REF)
        if not observed.keys() <= expected.keys():
            raise ValueError("Choose at most 200 trials with the reference seed.")
        keys = sorted(observed)
        np.testing.assert_allclose([observed[k] for k in keys], [expected[k] for k in keys],
                                   rtol=1e-6, atol=1e-7)
        print("All rerun paths match the corresponding reference paths.")


if __name__ == "__main__":
    main()
