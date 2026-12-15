"""python -m peakprom.demo: the same arrays as SciPy, and the time scipy.signal.peak_prominences takes, on this machine.

Each line times `scipy.signal.peak_prominences(x, peaks)` once with SciPy as installed and once after
`peakprom.install()`, with `peaks = scipy.signal.find_peaks(x)[0]`, and compares the three arrays byte for byte
(and the warnings, if any). Signals (all synthetic; t = 0 .. n - 1 as float):
  ramp   1e-3 * t + sin(2 * pi * t / 10)           n = 100,000, 200,000, 400,000, 800,000
  walk   cumsum(standard normal)                    n = 400,000, 1,600,000, 6,400,000
  noise  standard normal                            n = 400,000, 1,600,000, 6,400,000
Random signals come from numpy.random.default_rng(20261214), a new generator for each signal. A last line times
`scipy.signal.find_peaks(x, prominence=0.5, width=2)` on the 400,000-sample walk both ways and compares the peaks
and every property array byte for byte. Exit code 0 only if everything compared identical.
--quick uses small sizes (for the tests).
"""
import argparse
import platform
import sys
import time
import warnings

import numpy as np
import scipy
import scipy.signal

import peakprom

SEED = 20261214
CASES = (("ramp", (100_000, 200_000, 400_000, 800_000)),
         ("walk", (400_000, 1_600_000, 6_400_000)),
         ("noise", (400_000, 1_600_000, 6_400_000)))
END_TO_END = 400_000
QUICK_CASES = (("ramp", (3_000, 6_000)), ("walk", (20_000,)), ("noise", (20_000,)))
QUICK_END_TO_END = 20_000
FIND_PEAKS_ARGS = {"prominence": 0.5, "width": 2}


def versions_line():
    return (f"peakprom {peakprom.__version__} | scipy {scipy.__version__} | numpy {np.__version__} | "
            f"Python {platform.python_version()} | {platform.system()} {platform.machine()}")


def make_signal(kind, n):
    if kind == "ramp":
        t = np.arange(n, dtype=np.float64)
        return 1e-3 * t + np.sin(2 * np.pi * t / 10)
    rng = np.random.default_rng(SEED)
    if kind == "walk":
        return np.cumsum(rng.standard_normal(n))
    if kind == "noise":
        return rng.standard_normal(n)
    raise ValueError(kind)


def timed(fn, *args, **kwargs):
    """(seconds, result, warnings as (category, message, file, line))."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = time.perf_counter()
        res = fn(*args, **kwargs)
        dt = time.perf_counter() - t
    return dt, res, [(w.category, str(w.message), w.filename, w.lineno) for w in caught]


def same_arrays(a, b):
    return len(a) == len(b) and all(
        u.dtype == w.dtype and u.shape == w.shape and u.tobytes() == w.tobytes() for u, w in zip(a, b))


def both_ways(fn, *args, **kwargs):
    """Time fn once with SciPy as installed and once with peakprom installed."""
    a = timed(fn, *args, **kwargs)
    with peakprom.patched():
        b = timed(fn, *args, **kwargs)
    return a, b


def prominence_line(kind, n):
    x = make_signal(kind, n)
    peaks = scipy.signal.find_peaks(x)[0]
    (ta, ra, wa), (tb, rb, wb) = both_ways(scipy.signal.peak_prominences, x, peaks)
    same = same_arrays(ra, rb) and wa == wb
    print(f"{kind:<5} {n:>9,} samples {peaks.shape[0]:>9,} peaks: scipy {ta:8.3f} s, installed {tb:8.4f} s, "
          f"{ta / tb:7.1f}x; identical: {'yes' if same else 'NO'}", flush=True)
    return same


def find_peaks_line(n):
    x = make_signal("walk", n)
    (ta, (pa, propa), wa), (tb, (pb, propb), wb) = both_ways(scipy.signal.find_peaks, x, **FIND_PEAKS_ARGS)
    same = (same_arrays([pa], [pb]) and sorted(propa) == sorted(propb)
            and same_arrays([propa[k] for k in sorted(propa)], [propb[k] for k in sorted(propa)]) and wa == wb)
    print(f"find_peaks(x, prominence=0.5, width=2), walk {n:,} samples: scipy {ta:8.3f} s, installed {tb:8.4f} s, "
          f"{ta / tb:7.1f}x; {pa.shape[0]:,} peaks; peaks and {len(propa)} property arrays identical: "
          f"{'yes' if same else 'NO'}", flush=True)
    return same


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="python -m peakprom.demo", description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sizes (seconds instead of about a minute)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cases, e2e = (QUICK_CASES, QUICK_END_TO_END) if args.quick else (CASES, END_TO_END)
    t0 = time.perf_counter()
    print(versions_line(), flush=True)
    was = peakprom.is_installed()
    peakprom.uninstall()
    try:
        ok = True
        for kind, sizes in cases:
            for n in sizes:
                ok &= prominence_line(kind, n)
        ok &= find_peaks_line(e2e)
    finally:
        if was:
            peakprom.install()
    if ok:
        print(f"RESULT: all identical; total wall time {time.perf_counter() - t0:.1f} s")
        return 0
    print("RESULT: DIFFERENCE FOUND")
    return 1


if __name__ == "__main__":
    sys.exit(main())
