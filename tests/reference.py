"""SciPy's own function (a reference kept here, taken from the compiled module itself, which install() never
touches), the random inputs of the tests, and the comparison of two calls.

A call's outcome is ("ok", (dtype, shape, bytes) of each array) or ("raise", type, message), plus every warning as
(category, message, file, line). The file and line are compared too: calls are made from one line in `outcome`, so
SciPy's warning (stacklevel=2 from compiled code) and peakprom's must name the same caller line.
"""
import os
import sys
import warnings

import numpy as np
from scipy.signal import _peak_finding_utils

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SCIPY_OWN = _peak_finding_utils._peak_prominences

# special values mixed into the small signals
NAN_A = np.frombuffer(bytes.fromhex("010000000000f87f"), dtype=np.float64)[0]       # NaN with a payload
NAN_B = np.frombuffer(bytes.fromhex("000000000000f8ff"), dtype=np.float64)[0]       # NaN with the sign bit set
SPECIAL = (np.nan, NAN_A, NAN_B, np.inf, -np.inf, 0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308,
           -2.2250738585072014e-308, 1e308, -1e308)
INTP_MAX = int(np.iinfo(np.intp).max)


def outcome(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = fn(*args, **kwargs)
        except Exception as e:                                          # noqa: BLE001 - every exception is compared
            res = ("raise", type(e), str(e))
        else:
            res = ("ok", describe(res))
    return res, [(w.category, str(w.message), w.filename, w.lineno) for w in caught]


def describe(arrays):
    return tuple((type(a), a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes()) for a in arrays)


def small_signal(rng, max_n=60):
    """A short signal of small integers (ties and plateaus), with special values mixed in."""
    n = int(rng.integers(0, max_n + 1))
    kind = rng.integers(0, 4)
    if kind == 0:
        x = rng.integers(-3, 4, n).astype(np.float64)
    elif kind == 1:                                   # plateaus: runs of equal values
        x = np.repeat(rng.integers(-2, 3, n), rng.integers(1, 5, n))[:n].astype(np.float64)
    elif kind == 2:                                   # a trend with ties
        x = np.round(np.arange(n) * rng.choice([-0.5, 0.25, 0.5]) + rng.integers(-2, 3, n))
    else:
        x = rng.choice(np.array(SPECIAL + (1.0, -1.0, 2.0)), n)
    if n and rng.random() < 0.6:
        for _ in range(int(rng.integers(1, 4))):
            x[rng.integers(0, n)] = rng.choice(np.array(SPECIAL))
    return x


def any_peaks(rng, n, k=None):
    """Any indices: duplicates, unsorted, not local maxima; sometimes an invalid one somewhere."""
    if k is None:
        k = int(rng.integers(0, 2 * n + 3))
    peaks = rng.integers(0, max(n, 1), k)
    if n == 0 or rng.random() < 0.08:
        for _ in range(int(rng.integers(1, 3))):
            pos = int(rng.integers(0, peaks.shape[0] + 1))
            peaks = np.insert(peaks, pos, rng.choice([-1, -7, n, n + 3]))
    return peaks.astype(np.intp)


def any_wlen(rng, n):
    """wlen as SciPy's wrapper passes it (an intp; -1 for none)."""
    return int(rng.choice([-1, -1, -1, -5, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, max(n, 2), 2 * n + 1,
                           1 << 40, INTP_MAX, -INTP_MAX - 1]))


def long_signal(rng, n):
    """Longer signals whose walks are long (so that the trees are used), with ties, plateaus and specials."""
    t = np.arange(n, dtype=np.float64)
    kind = rng.integers(0, 5)
    if kind == 0:
        x = 1e-3 * t + np.sin(2 * np.pi * t / rng.integers(5, 30))
    elif kind == 1:
        x = np.round(np.cumsum(rng.standard_normal(n)))
    elif kind == 2:
        x = np.cumsum(rng.standard_normal(n))
    elif kind == 3:
        x = np.round(3e-3 * t + 2 * np.sin(2 * np.pi * t / rng.integers(5, 60)))
    else:
        x = rng.integers(-5, 6, n).astype(np.float64)
    if rng.random() < 0.5:
        x = x[::-1].copy()
    if rng.random() < 0.5:
        m = int(rng.integers(1, 6))
        x[rng.integers(0, n, m)] = rng.choice(np.array(SPECIAL), m)
    return x


def outcome_pair(fn_a, fn_b, *args, **kwargs):
    """outcome() of two functions called with the same arguments from the same line (so a warning issued for
    the caller of `outcome` names the same file and line for both)."""
    return [outcome(fn, *args, **kwargs) for fn in (fn_a, fn_b)]
