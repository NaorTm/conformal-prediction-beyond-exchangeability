"""Independent reference computations and time-order checks. Run python -m unittest."""
import unittest
from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from conformal import (Settings, change_statistics, evaluate, forecast,
                       restart_path, weighted_cutoff)


def direct_interval(x, y, t, fit_start, cal_start, fit_rho, cal_rho, alpha):
    """Slow reference. Fit by SVD, then explicitly add +infinity to the list."""
    fit = np.arange(fit_start, t, 2)
    cal = np.arange(cal_start + 1, t, 2)
    w = fit_rho ** ((t - fit) / 2)
    beta = np.linalg.lstsq(x[fit] * w[:, None], y[fit] * w, rcond=None)[0]
    pairs = [(abs(y[i] - x[i] @ beta), cal_rho**(t-i)) for i in cal]
    pairs.append((np.inf, 1.0))
    target = (1 - alpha) * sum(mass for _, mass in pairs)
    cumulative = 0.
    for q, mass in sorted(pairs):
        cumulative += mass
        if cumulative >= target:
            break
    return x[t] @ beta + np.array([-q, q])


class CalibrationTests(unittest.TestCase):
    def test_corrected_rank(self):
        for n in range(1, 80):
            scores = np.arange(n, 0, -1)
            rank = int(np.ceil((n + 1)*0.9))
            q = weighted_cutoff(scores, np.ones(n))
            self.assertEqual(q, rank if rank <= n else np.inf)

    def test_insufficient_mass_and_ties(self):
        self.assertTrue(np.isinf(weighted_cutoff([], [])))
        self.assertTrue(np.isinf(weighted_cutoff([1., 2.], [0., 0.])))
        self.assertTrue(np.isinf(weighted_cutoff(np.ones(20), np.full(20, .4))))
        self.assertEqual(weighted_cutoff([1, 2, 2, 8], [0., .5, 1., .5], .5), 2)
        self.assertEqual(weighted_cutoff([3, 2, 1], [1, 1, 1], .50), 2)

    def test_invalid_input(self):
        for w in ([-1], [1.01], [np.nan]):
            with self.assertRaises(ValueError):
                weighted_cutoff([1.], w)
        with self.assertRaises(ValueError):
            weighted_cutoff([1.], [1.], 0.)

    def test_closed_endpoints_and_score(self):
        bounds = np.array([[1., 4.]]*4)
        expected = [[1, 3, 3], [1, 3, 3], [0, 3, 23], [0, 3, 43]]
        assert_array_equal(evaluate(bounds, np.array([1, 4, 5, -1])), expected)


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(193)
        cls.x = rng.normal(size=(340, 4))
        cls.y = cls.x[:, 0] + rng.normal(size=len(cls.x))
        cls.y[160:] += 5*cls.x[160:, 2]
        cls.t, cls.pred, cls.diag = forecast(cls.x, cls.y, sensitivity=(5, 12))

    def test_peak_rule_is_causal(self):
        stats = [0, 0, 0, 9, 12, 10, 8, 9, 9]
        assert_array_equal(restart_path(stats, 2, 8), [0, 0, 0, 1, 2, 2, 2, 5, 5])
        self.assertTrue(np.any(self.diag["start"] > 0))
        self.assertTrue(np.all(np.diff(self.diag["start"]) >= 0))
        self.assertGreaterEqual(np.min((self.t-self.diag["start"])//2), 11)
        self.assertTrue(np.isfinite(self.pred["joint"]).all())

    def test_training_only(self):
        alt = self.y.copy()
        alt[1::2] *= -100
        _, _, changed = forecast(self.x, alt)
        assert_array_equal(self.diag["start"], changed["start"])
        assert_allclose(self.diag["stat"], changed["stat"])

    def test_direct_statistic(self):
        def rss(x, y):
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            return np.sum((y - x @ b)**2)
        x, y = self.x[::2], self.y[::2]
        stats = change_statistics(x, y)
        for j in range(64, len(y)+1):
            first, last = slice(j-64, j-12), slice(j-12, j)
            both = slice(j-64, j)
            sep = rss(x[first], y[first]) + rss(x[last], y[last])
            self.assertAlmostEqual(stats[j], (rss(x[both], y[both])-sep)*14/sep, places=8)

    def test_reference_across_split_parities_and_restarts(self):
        for row in [0, 1, 61, 86, 87, 95, 140, 239]:
            s, t = self.diag["start"][row], self.t[row]
            for name, args in {"split": (0, 0, 1., 1.), "weighted_ls": (0, 0, 1., .99),
                               "base": (0, 0, .99, .99), "joint": (s, s, .99, .99),
                               "cal_only": (0, s, .99, .99), "fit_only": (s, 0, .99, .99)}.items():
                expected = direct_interval(self.x, self.y, t, *args, .1)
                assert_allclose(self.pred[name][row], expected, atol=1e-9)

    def test_test_label_and_future_rows_are_irrelevant(self):
        for t in (159, 160, 181, 200, 203, 298):
            x, y = self.x.copy(), self.y.copy()
            y[t:] = 1.e3
            x[t+1:] = -2.e2
            _, alternative, _ = forecast(x, y, sensitivity=(5, 12), batch_size=17)
            through = self.t <= t
            for method in self.pred:
                assert_allclose(self.pred[method][through], alternative[method][through], atol=1e-8)

    def test_no_alarm_and_no_decay_reduce_to_split(self):
        _, pred, _ = forecast(self.x, self.y, replace(Settings(), rho=1., threshold=np.inf))
        for bounds in pred.values():
            assert_allclose(pred["split"], bounds)


if __name__ == "__main__":
    unittest.main()
