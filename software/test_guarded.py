"""Independent calculations for the information floor and its temporal safeguards."""
from dataclasses import replace
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from conformal import Settings, forecast, old_weight, weakest_fraction


def reference(x, y, t, cut, floor=.1, fixed=None):
    """SVD whitening + a direct least-squares fit on each weighted row."""
    fit = np.arange(0, t, 2)
    even = np.arange(1, t, 2)
    decay = .99**(t-fit)
    xx = x[fit] * np.sqrt(decay)[:, None]
    u, s, _ = np.linalg.svd(xx, full_matrices=False)
    if s[-1] <= s[0]*1.e-12:
        raise ValueError("Reference requires full rank.")
    r = np.linalg.svd(u[fit >= cut], compute_uv=False)[-1]**2
    gamma = (floor-r)/(1-r) if r < floor else 0.
    if fixed is not None:
        gamma = fixed
    weights = np.sqrt(decay * np.where(fit < cut, gamma, 1.))
    b = np.linalg.lstsq(weights[:, None]*x[fit], weights*y[fit], rcond=None)[0]
    w = .99**(t-even) * np.where(even < cut, gamma, 1.)
    scores = sorted(zip(abs(y[even] - x[even] @ b), w))
    scores.append((np.inf, 1.))
    target = .90*sum(weight for _, weight in scores)
    acc = 0.
    for q, weight in scores:
        acc += weight
        if acc >= target:
            break
    return r, gamma, x[t] @ b + np.array([-q, q])


class MatrixTests(unittest.TestCase):
    def test_closed_form_and_endpoints(self):
        r = np.array([0., .04, .1, .45, 1.])
        assert_allclose(old_weight(r, .1), [.10, .0625, 0, 0, 0])
        assert_allclose(old_weight(r, 0), 0)
        assert_allclose(old_weight(r, 1), 1)
        for bad in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                old_weight(r, bad)

    def test_all_directions_minimality_and_leverage(self):
        rng = np.random.default_rng(52)
        for d in (2, 4, 7):
            a = rng.normal(size=(40, d))
            b = rng.normal(size=(12, d))
            b[:, 0] *= .01
            h = b.T@b
            g = a.T@a + h
            r = weakest_fraction(g[None], h[None])[0]
            gamma = float(old_weight(r, .10))
            self.assertGreater(gamma, .09)
            protected = h + gamma*(g-h)
            low = np.linalg.eigvalsh(protected-.10*g)[0]
            self.assertAlmostEqual(low, 0., places=9)
            lower = protected - .0001*(g-h)
            self.assertLess(np.linalg.eigvalsh(lower-.10*g)[0], 0.)
            bound = 10*np.linalg.inv(g) - np.linalg.inv(protected)
            self.assertGreaterEqual(np.linalg.eigvalsh(bound)[0], -1e-10)

    def test_singular_design_falls_back_individually(self):
        eye = np.eye(3)
        all_rows = np.array([eye, np.diag([1., 1., 0.]), 2*eye])
        recent = np.array([.5*eye, all_rows[1], .1*eye])
        r = weakest_fraction(all_rows, recent)
        assert_allclose(r, [.5, -1., .05])
        assert_allclose(old_weight(r, .10), [0., 1., .05/.95])


class ProtectedForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(504)
        cls.x = rng.normal(size=(330, 4))
        cls.x[160:210, 3] *= .01
        cls.y = rng.normal(size=330) + cls.x[:, 0]
        cls.y[160:] += 6*cls.x[160:, 1]
        cls.t, cls.iv, cls.d = forecast(cls.x, cls.y, floors=(.05, .2), fixed=True)

    def test_against_independent_svd(self):
        protected = np.flatnonzero(self.d["retention"])
        self.assertGreater(len(protected), 10)
        for i in [0, 60, *protected, len(self.t)-1]:
            t, cut = self.t[i], self.d["start"][i]
            r, gamma, bounds = reference(self.x, self.y, t, cut)
            assert_allclose(self.d["fraction"][i], r, atol=2e-11)
            assert_allclose(self.d["retention"][i], gamma, atol=2e-11)
            assert_allclose(self.iv["guarded"][i], bounds, atol=2e-9)
            fixed = reference(self.x, self.y, t, cut, fixed=.1)[2]
            assert_allclose(self.iv["fixed"][i], fixed, atol=2e-9)

    def test_no_calibration_or_test_leakage(self):
        x, y = self.x.copy(), self.y.copy()
        y[1::2] += 100
        x[1::2] *= 19
        _, _, alt = forecast(x, y)
        for key in self.d:
            assert_allclose(self.d[key], alt[key])
        for t in (176, 195, 210):
            x, y = self.x.copy(), self.y.copy()
            x[t:] *= 5
            y[t:] = -400
            _, _, alt = forecast(x, y)
            for key in self.d:
                assert_allclose(self.d[key][self.t <= t], alt[key][self.t <= t], atol=1e-10)

    def test_information_floor_endpoints_match_comparators(self):
        for floor, expected in [(0, "joint"), (1, "base")]:
            _, vals, _ = forecast(self.x, self.y, replace(Settings(), floor=floor))
            assert_array_equal(vals["guarded"], self.iv[expected])

    def test_singular_future_cannot_change_earlier_solver(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(400, 4))
        y = x[:, 0] + rng.normal(size=len(x))
        y[160:] += 6*x[160:, 3]
        x[:, 3] *= 1.e-9
        modified = x.copy()
        modified[260:] = 0.
        t, before, _ = forecast(x, y)
        _, after, _ = forecast(modified, y)
        for name in before:
            assert_allclose(after[name][t < 260], before[name][t < 260], atol=1.e-8)

    def test_change_of_units(self):
        z = self.x @ np.array([[1., .5, 0., 0.], [0., .02, 0., 0.],
                              [0., 0., 2., 0.], [0., 0., 0., 10.]])
        _, vals, d = forecast(z, self.y)
        assert_array_equal(self.d["start"], d["start"])
        assert_allclose(self.d["fraction"], d["fraction"], atol=1e-9)
        assert_allclose(self.iv["guarded"], vals["guarded"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
