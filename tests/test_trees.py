"""The tree searches against plain loops, on random signals with ties, NaN and infinities."""
import unittest

import numpy as np

import reference  # noqa: F401  (puts the tree root on sys.path)
from peakprom import _core

TREE_ROUNDS = 300


def plain_walk(x, p, to_left):
    """SciPy's walk without a window: (stop, base); stop is the first index past p on that side failing `<= v`."""
    v = x[p]
    step = -1 if to_left else 1
    i = p + step
    best, base = v, p
    while 0 <= i < x.shape[0] and x[i] <= v:
        if x[i] < best:
            best, base = x[i], i
        i += step
    return i, base


class Trees(unittest.TestCase):
    def test_walk_and_searches_against_loops(self):
        rng = np.random.default_rng(4)
        for r in range(TREE_ROUNDS):
            n = int(rng.integers(1, 300))
            x = rng.integers(-4, 5, n).astype(np.float64)
            for value in (np.nan, np.inf, -np.inf, -0.0):
                if rng.random() < 0.3:
                    x[rng.integers(0, n, 2)] = value
            size = 2
            while size < n:
                size *= 2
            tmax = _core._tree(x, size, -np.inf, np.maximum)
            tmin = _core._tree(x, size, np.inf, np.fmin)
            p = rng.integers(0, n, 50).astype(np.int64)
            v = x[p]
            for to_left in (True, False):
                stop, base = _core._walk(tmax, tmin, size, p, v, to_left)
                for j in range(p.shape[0]):
                    s, b = plain_walk(x, int(p[j]), to_left)
                    if not to_left and s == n:
                        s = int(stop[j]) if stop[j] >= n else -99     # no stop: any index past the signal
                    with self.subTest(round=r, peak=int(p[j]), to_left=to_left):
                        self.assertEqual((int(stop[j]), int(base[j])), (s, b))
            # range minimum and the nearest-leaf searches on ranges without NaN
            a = rng.integers(0, n, 50)
            b = np.minimum(a + rng.integers(0, 40, 50), n - 1)
            clean = np.array([not np.isnan(x[i:j + 1]).any() for i, j in zip(a, b)])
            a, b = a[clean], b[clean]
            m = _core._range_min(tmin, size, a, b)
            self.assertTrue(all(m[i] == x[a[i]:b[i] + 1].min() for i in range(a.shape[0])))
            right = _core._rightmost(tmin, size, b, m, _core._at_most)
            left = _core._leftmost(tmin, size, a, m, _core._at_most, size)
            for i in range(a.shape[0]):
                seg = x[a[i]:b[i] + 1]
                hits = np.flatnonzero(seg <= m[i])
                self.assertEqual((int(left[i]), int(right[i])), (a[i] + hits[0], a[i] + hits[-1]))


if __name__ == "__main__":
    unittest.main()
