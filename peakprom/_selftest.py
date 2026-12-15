"""The comparison install() runs before patching: differences() returns what differs from SciPy's own function
(an empty list: nothing).

SIGNALS random signals (small integer values for ties and plateaus, with NaN, +-inf and signed zeros mixed in, and
some longer ones with a trend so that the trees are used), each with random peak indices (any index, duplicates,
unsorted, sometimes an invalid one) and a random wlen; every call is made with SciPy's function, with the automatic
route, with every peak sent to the trees and with every peak sent to the dense route. Arrays are compared by dtype,
shape and bytes; exceptions by type and message; warnings by category and message.
"""
import warnings

import numpy as np

from . import _core

SEED = 20261214
SIGNALS = 300


def outcome(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = fn(*args, **kwargs)
        except Exception as e:                                          # noqa: BLE001 - every exception is compared
            res = ("raise", type(e), str(e))
        else:
            res = ("ok",) + tuple((a.dtype.str, a.shape, a.tobytes()) for a in res)
    return res, [(w.category, str(w.message)) for w in caught]


def signal(rng):
    kind = rng.integers(0, 4)
    if kind == 3:
        n = int(rng.integers(1500, 4000))
        t = np.arange(n, dtype=np.float64)
        x = np.round(2e-3 * t + np.sin(2 * np.pi * t / rng.integers(5, 40)), int(rng.integers(0, 3)))
        if rng.random() < 0.5:
            x = x[::-1].copy()
    else:
        n = int(rng.integers(0, 40))
        x = rng.integers(-3, 4, n).astype(np.float64)
    if n:
        for value in (np.nan, np.inf, -np.inf, 0.0, -0.0):
            if rng.random() < 0.25:
                x[rng.integers(0, n, int(rng.integers(1, 3)))] = value
    return x


def call_args(rng, x):
    n = x.shape[0]
    k = int(rng.integers(0, 2 * n + 2)) if n < 100 else int(rng.integers(1, 200))
    peaks = rng.integers(0, max(n, 1), k).astype(np.intp)
    if n == 0 or rng.random() < 0.05:
        peaks = np.append(peaks, rng.choice([-1, n, n + 5])).astype(np.intp)
    wlen = int(rng.choice([-1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9, 2 * n + 1, (1 << 63) - 1]))
    return peaks, wlen


def differences():
    found = []
    rng = np.random.default_rng(SEED)
    saved = dict(_core.STATS)
    try:
        for i in range(SIGNALS):
            x = signal(rng)
            peaks, wlen = call_args(rng, x)
            want = outcome(_core.ORIGINAL, x, peaks, wlen)
            for route in (None, "trees", "dense"):
                got = outcome(_compute_and_warn, x, peaks, wlen, route)
                if got != want:
                    found.append(f"signal {i} (n={x.shape[0]}, {peaks.shape[0]} peaks, wlen={wlen}, route={route})")
    finally:
        _core.STATS.update(saved)
    return found


def _compute_and_warn(x, peaks, wlen, route):
    prom, left, right, zero = _core.compute(x, peaks, wlen, route)
    if zero:
        warnings.warn(_core.WARNING_MESSAGE, _core.PeakPropertyWarning)
    return prom, left, right
