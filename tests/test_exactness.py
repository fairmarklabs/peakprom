"""peakprom's _peak_prominences against SciPy's own: arrays (dtype, shape, bytes), exceptions (type, message) and
warnings (category, message, file, line), with the automatic route and with every peak forced to each route."""
import unittest
import warnings

import numpy as np
import scipy.signal

from reference import SCIPY_OWN, any_peaks, any_wlen, long_signal, outcome, outcome_pair, small_signal

import peakprom
from peakprom import _core

SMALL_SIGNALS = 4000
LONG_SIGNALS = 60
LONG_SIZES = (3000, 40000)
MEDIUM_SIGNALS = 300


def forced(route):
    def call(x, peaks, wlen):
        prom, left, right, zero = _core.compute(x, peaks, wlen, route)
        if zero:
            warnings.warn(_core.WARNING_MESSAGE, _core.PeakPropertyWarning, stacklevel=2)
        return prom, left, right
    return call


class Exactness(unittest.TestCase):
    def setUp(self):
        peakprom.reset_stats()

    def check(self, x, peaks, wlen, label, routes=("trees",)):
        want, got = outcome_pair(SCIPY_OWN, _core._peak_prominences, x, peaks, wlen)
        self.assertEqual(got, want, f"{label}: automatic route")
        for route in routes:            # forced routes warn from another frame: category and message compared
            got_r = outcome(forced(route), x, peaks, wlen)
            self.assertEqual((got_r[0], [w[:2] for w in got_r[1]]), (want[0], [w[:2] for w in want[1]]),
                             f"{label}: route {route}")

    def test_small_random_signals(self):
        rng = np.random.default_rng(1)
        for i in range(SMALL_SIGNALS):
            x = small_signal(rng)
            self.check(x, any_peaks(rng, x.shape[0]), any_wlen(rng, x.shape[0]), f"small {i}",
                       routes=("trees", "dense", "scipy"))
        for key in ("peaks_trees", "peaks_dense", "peaks_scipy", "calls_scipy_only", "calls_dense"):
            self.assertGreater(_core.STATS[key], 0, key)

    def test_long_signals_use_both_routes(self):
        rng = np.random.default_rng(2)
        mixed = 0
        for i in range(LONG_SIGNALS):
            n = int(rng.integers(*LONG_SIZES))
            x = long_signal(rng, n)
            peaks = scipy.signal.find_peaks(x)[0] if rng.random() < 0.6 else any_peaks(rng, n, int(rng.integers(1, 3000)))
            wlen = int(rng.choice([-1, -1, 3, 101, 2049, 2050, 5001, 3 * n]))
            before = dict(_core.STATS)
            want, got = outcome_pair(SCIPY_OWN, _core._peak_prominences, x, peaks, wlen)
            self.assertEqual(got, want, f"long {i} n={n} wlen={wlen}: automatic route")
            used_trees = _core.STATS["peaks_trees"] - before["peaks_trees"]
            used_scipy = _core.STATS["peaks_scipy"] - before["peaks_scipy"]
            mixed += used_trees > 0 and used_scipy > 0
            self.check(x, peaks, wlen, f"long {i} n={n} wlen={wlen}")
        self.assertGreater(_core.STATS["peaks_trees"], 10000)
        self.assertGreater(mixed, 10)

    def test_medium_signals_every_route(self):
        rng = np.random.default_rng(8)
        for i in range(MEDIUM_SIGNALS):
            n = int(rng.integers(500, 3000))
            x = long_signal(rng, n)
            peaks = any_peaks(rng, n, int(rng.integers(1, 80)))
            wlen = int(rng.choice([-1, -1, 3, 101, 1025, 1026, 2051, 3 * n]))
            self.check(x, peaks, wlen, f"medium {i} n={n} wlen={wlen}", routes=("trees", "dense", "scipy"))

    def test_which_route_answers(self):
        def route_of(x, peaks, wlen=-1):
            peakprom.reset_stats()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _core._peak_prominences(x, np.asarray(peaks, dtype=np.intp), wlen)
            s = _core.STATS
            return tuple(name for name in ("scipy", "dense", "trees") if s[f"peaks_{name}"])
        noise = np.random.default_rng(20261214).standard_normal(10_000)
        t = np.arange(400_000, dtype=np.float64)
        ramp = 1e-3 * t + np.sin(2 * np.pi * t / 10)
        self.assertEqual(route_of(noise, scipy.signal.find_peaks(noise)[0]), ("scipy",))   # long ones within budget
        self.assertEqual(route_of(ramp, scipy.signal.find_peaks(ramp)[0]), ("scipy", "trees"))
        self.assertEqual(route_of(ramp, scipy.signal.find_peaks(ramp)[0], 2049), ("scipy",))  # half 1024: short
        self.assertEqual(route_of(ramp, scipy.signal.find_peaks(ramp)[0], 2051), ("scipy", "trees"))
        short = ramp[:1000]                     # every walk is short; peak 0 can have prominence 0
        self.assertEqual(route_of(short, np.append(scipy.signal.find_peaks(short)[0], 0)), ("scipy", "dense"))
        self.assertEqual(route_of(np.zeros(5000), np.arange(5000)), ("trees",))

    def test_named_corners(self):
        nan, inf = np.nan, np.inf
        cases = [
            ([], [], -1), ([], [0], -1), ([1.0], [0], -1), ([1.0], [0, 0], 3), ([1.0], [1], -1),
            ([0.0, 1.0, 1.0, 1.0, 0.0], [1, 2, 3, 2], -1),                 # plateau, any position on it
            ([1.0, 0.0, 1.0, 0.0, 1.0], [1, 3], -1),                       # peaks that are minima
            ([0.0, -0.0, 1.0, -0.0, 0.0], [2, 1, 3], -1),                  # signed zeros: which minimum is kept
            ([-0.0, -0.0, -0.0], [0, 1, 2], -1), ([0.0, -0.0, 0.0], [1], -1),
            ([nan, 1.0, nan], [0, 1, 2], -1), ([1.0, nan, 0.0, 2.0], [1, 2, 3], 3),
            ([inf, inf, 0.0, inf], [0, 1, 3], -1), ([-inf, -inf, 1.0], [0, 1, 2], -1),
            ([5e-324, 0.0, 1e-323, 0.0], [0, 2], -1), ([2.0, 1.0, 3.0, 1.0, 2.0], [2], 2),
            ([2.0, 1.0, 3.0, 1.0, 2.0], [2], 4), ([2.0, 1.0, 3.0, 1.0, 2.0], [2], 5),
            ([2.0, 1.0, 3.0, 1.0, 2.0], [2], 1 << 62), ([2.0, 1.0, 3.0, 1.0, 2.0], [2, 9, -1], -1),
            ([2.0, 1.0, 3.0, 1.0, 2.0], [-1, 9], -1),
        ]
        for xs, ps, w in cases:
            x = np.array(xs, dtype=np.float64)
            self.check(x, np.array(ps, dtype=np.intp), w, f"{xs} {ps} {w}", routes=("trees", "dense", "scipy"))

    def test_first_invalid_peak_in_array_order_and_no_warning(self):
        x = np.array([0.0, 1.0, 1.0, 0.0])                  # peak 0 alone would warn
        want, got = outcome_pair(SCIPY_OWN, _core._peak_prominences, x, np.array([0, 2, 7, -3], dtype=np.intp), -1)
        self.assertEqual(got, want)
        self.assertEqual(got, (("raise", ValueError, "peak 7 is not a valid index for `x`"), []))

    def test_numpy_error_settings_do_not_matter(self):
        x = np.array([inf_ for inf_ in (np.inf, np.inf, -np.inf, -np.inf, np.nan, 1.0)])
        peaks = np.arange(6, dtype=np.intp)
        with np.errstate(all="raise"):
            want, got = outcome_pair(SCIPY_OWN, _core._peak_prominences, x, peaks, -1)
            self.assertEqual(got, want)
            self.assertEqual(len(want[1]), 1)
            self.assertEqual(outcome(forced("trees"), x, peaks, -1)[0], want[0])

    def test_unusual_arguments_go_to_scipy_unchanged(self):
        import array
        x = np.array([0.0, 2.0, 1.0, 3.0, 0.0])
        p = np.array([1, 3], dtype=np.intp)
        calls = [
            ((x, p), {}), ((x, p, 3, 4), {}), ((x, p), {"wlen": 3}), ((), {"x": x, "peaks": p, "wlen": 3}),
            ((x, p), {"wlen": 3, "other": 1}), ((x, p, 3.5), {}), ((x, p, True), {}), ((x, p, None), {}),
            ((x, p, 1 << 63), {}), ((x, p, np.uint64(3)), {}), ((x.astype(np.float32), p, 3), {}),
            ((x[::2], p[:1], -1), {}), ((x.astype(">f8"), p, -1), {}), ((list(x), p, -1), {}),
            ((array.array("d", x), p, -1), {}), ((x, p.astype(np.int32), -1), {}), ((None, p, -1), {}),
            ((x.reshape(1, 5), p, -1), {}), ((np.zeros((0,)), np.zeros(0, np.intp), -1), {}),
            ((array.array("d", x), np.array([0, 1], np.intp), -1), {}),        # warns
        ]
        peakprom.reset_stats()
        for args, kwargs in calls:
            with self.subTest(args=[type(a).__name__ for a in args], kwargs=sorted(kwargs)):
                want, got = outcome_pair(SCIPY_OWN, _core._peak_prominences, *args, **kwargs)
                # a passed-through call warns from SciPy's code one frame deeper: file and line differ (README)
                self.assertEqual((got[0], [w[:2] for w in got[1]]), (want[0], [w[:2] for w in want[1]]))
        # plain calls: wlen as keyword, all three as keywords, the empty pair
        self.assertEqual(peakprom.STATS["calls_passed"], len(calls) - 3)

    def test_results_are_new_writeable_arrays(self):
        rng = np.random.default_rng(3)
        x = np.cumsum(rng.standard_normal(20000))
        peaks = scipy.signal.find_peaks(x)[0]
        for res in (_core._peak_prominences(x, peaks, -1), SCIPY_OWN(x, peaks, -1)):
            for a in res:
                self.assertTrue(a.flags.owndata and a.flags.writeable and a.flags.c_contiguous)
                self.assertIsNone(a.base)


if __name__ == "__main__":
    unittest.main()
