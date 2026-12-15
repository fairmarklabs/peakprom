"""SciPy's public functions with and without peakprom installed, and peakprom.peak_prominences: the same arrays,
exceptions and warnings (with the warning's file and line), for ordinary and odd arguments."""
import unittest

import numpy as np
import scipy.signal

from reference import any_peaks, long_signal, outcome, small_signal

import peakprom

WRAPPER_SIGNALS = 600
FIND_PEAKS_SIGNALS = 40


def both(fn, *args, **kwargs):
    peakprom.uninstall()
    want = outcome(fn, *args, **kwargs)
    with peakprom.patched():
        got = outcome(fn, *args, **kwargs)
    return got, want


def find_peaks_outcome(x, **kwargs):
    def call():
        peaks, props = scipy.signal.find_peaks(x, **kwargs)
        return [peaks] + [props[k] for k in sorted(props)] + [np.array(sorted(props), dtype=object).astype(str)]
    return call


class Wrappers(unittest.TestCase):
    def tearDown(self):
        peakprom.uninstall()

    def test_peak_prominences_and_widths_on_random_signals(self):
        rng = np.random.default_rng(5)
        for i in range(WRAPPER_SIGNALS):
            x = small_signal(rng, 40)
            peaks = any_peaks(rng, x.shape[0])
            wlen = rng.choice(np.array([None, 2, 3, 3.1, 4, 4.0, 5.5, 1e9, 2 * x.shape[0] + 1], dtype=object))
            with self.subTest(i=i):
                got, want = both(scipy.signal.peak_prominences, x, peaks, wlen)
                self.assertEqual(got, want)
                self.assertEqual(outcome(peakprom.peak_prominences, x, peaks, wlen), want)
                got, want = both(scipy.signal.peak_widths, x, peaks, rel_height=float(rng.choice([0.0, 0.5, 1.0])),
                                 wlen=wlen)
                self.assertEqual(got, want)

    def test_find_peaks_with_prominence_and_width(self):
        rng = np.random.default_rng(6)
        for i in range(FIND_PEAKS_SIGNALS):
            n = int(rng.integers(2000, 30000))
            x = long_signal(rng, n)
            kwargs = [{"prominence": 0.5}, {"prominence": (0.1, 5)}, {"width": 2}, {"prominence": 0.5, "width": 2},
                      {"prominence": 1, "wlen": 501}, {"width": (1, 50), "rel_height": 0.9, "wlen": 4000.5},
                      {"prominence": 0.0, "plateau_size": 1, "height": 0.0, "distance": 3},
                      {"prominence": None, "width": None}][i % 8]
            with self.subTest(i=i, kwargs=kwargs):
                got, want = both(find_peaks_outcome(x, **kwargs))
                self.assertEqual(got, want)

    def test_odd_arguments_through_the_public_functions(self):
        x = np.array([0.0, 2.0, 1.0, 3.0, 1.0, 1.0, 4.0, 0.0])
        ro = x.copy()
        ro.flags.writeable = False
        cases = [
            (list(x), [1, 3]), (tuple(x), (3,)), (x.astype(np.float32), [1]), (x.astype(np.int64), [1, 3]),
            (ro, [1, 3, 6]), (np.repeat(x, 2)[::2], [1, 3]), (x, np.array([1, 3])[::-1]), (x, [1.0, 3.0]),
            (x, []), (x, np.array([], dtype=np.float64)), (x.reshape(2, 4), [1]), (x, [[1]]), (x, [1.5]),
            (x, [8]), (x, [-1]), (x, np.array([1, 3], dtype=np.uint64)), (x, np.array([1], dtype=np.int8)),
            ([], []), ([], [0]), (x, [6, 6, 6]),
        ]
        for xs, ps in cases:
            for wlen in (None, 1, 0.5, 2, 3.1, 1e30, np.float32(2.5), -3):
                with self.subTest(x=np.asarray(xs).dtype, peaks=ps, wlen=wlen):
                    got, want = both(scipy.signal.peak_prominences, xs, ps, wlen)
                    self.assertEqual(got, want)
                    self.assertEqual(outcome(peakprom.peak_prominences, xs, ps, wlen), want)
                    self.assertEqual(*both(scipy.signal.peak_widths, xs, ps, wlen=wlen))
                    self.assertEqual(*both(find_peaks_outcome(np.asarray(xs).ravel(), prominence=0, wlen=wlen)))

    def test_warning_points_at_the_same_line(self):
        x = np.array([1.0, 0.0, 2.0, 2.0])
        got, want = both(scipy.signal.peak_prominences, x, [0, 2])
        self.assertEqual(len(want[1]), 1)
        self.assertEqual(want[1][0][1], "some peaks have a prominence of 0")
        self.assertEqual(got, want)                       # category, message, file and line

    def test_end_to_end_long_walk(self):
        rng = np.random.default_rng(20261214)
        x = np.cumsum(rng.standard_normal(200_000))
        peakprom.reset_stats()
        got, want = both(find_peaks_outcome(x, prominence=0.5, width=2))
        self.assertEqual(got, want)
        self.assertEqual(want[0][0], "ok")
        self.assertGreater(peakprom.STATS["peaks_trees"], 1000)
        self.assertGreater(peakprom.STATS["peaks_scipy"], 1000)


if __name__ == "__main__":
    unittest.main()
