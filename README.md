# peakprom

`scipy.signal.peak_prominences` on an 800,000-sample signal with a trend took 18.339 s with SciPy 1.18.1 and 0.0499
s after `peakprom.install()` in run 1 on one Windows PC; the 7 runs of the command on three systems gave 306.4x to
514.1x at that size. On white noise, where SciPy's loop is already fast, the 7 runs gave 0.5x to 0.9x: there
peakprom made the call slower. In every run the prominences and the left and right bases were the same arrays as
SciPy's, byte for byte, and so were `find_peaks`' peaks and properties.

Measured with Python 3.13.15, SciPy 1.18.1 and numpy 2.5.3 on one Windows PC whose other load was not controlled,
and in two Linux containers on the same PC, without network: Linux A with Python 3.12.15, SciPy 1.18.1 and numpy
2.5.2, Linux B with Python 3.11.17, SciPy 1.17.1 and numpy 2.4.6; one timed run of each call per command. All
signals are synthetic: no recorded data was measured. Figures are statements about these runs, not promises.

```
pip install git+https://github.com/fairmarklabs/peakprom
python -m peakprom.demo        # 32.5 to 32.8 s in the 3 Windows runs below
```

The command times `scipy.signal.peak_prominences(x, peaks)` with `peaks = scipy.signal.find_peaks(x)[0]` once with
SciPy as installed and once after `peakprom.install()`, and compares the three arrays byte for byte, for a ramp
`1e-3 * t + sin(2 * pi * t / 10)` of 100,000, 200,000, 400,000 and 800,000 samples, a random walk
`cumsum(standard normal)` and white noise `standard normal` of 400,000, 1,600,000 and 6,400,000 samples each (random
signals from `numpy.random.default_rng(20261214)`). A last line does the same for
`scipy.signal.find_peaks(x, prominence=0.5, width=2)` on the 400,000-sample walk and compares the peaks and every
property array. It exits with code 1 if anything differs. Windows run 1 printed:

```
peakprom 0.1.0 | scipy 1.18.1 | numpy 2.5.3 | Python 3.13.15 | Windows AMD64
ramp    100,000 samples    10,000 peaks: scipy    0.290 s, installed   0.0053 s,    54.3x; identical: yes
ramp    200,000 samples    20,000 peaks: scipy    1.160 s, installed   0.0103 s,   112.3x; identical: yes
ramp    400,000 samples    40,000 peaks: scipy    4.541 s, installed   0.0217 s,   209.6x; identical: yes
ramp    800,000 samples    80,000 peaks: scipy   18.339 s, installed   0.0499 s,   367.8x; identical: yes
walk    400,000 samples   100,292 peaks: scipy    0.121 s, installed   0.0327 s,     3.7x; identical: yes
walk  1,600,000 samples   400,309 peaks: scipy    0.656 s, installed   0.1663 s,     3.9x; identical: yes
walk  6,400,000 samples 1,600,891 peaks: scipy    4.841 s, installed   0.8586 s,     5.6x; identical: yes
noise   400,000 samples   133,358 peaks: scipy    0.009 s, installed   0.0177 s,     0.5x; identical: yes
noise 1,600,000 samples   533,214 peaks: scipy    0.040 s, installed   0.0686 s,     0.6x; identical: yes
noise 6,400,000 samples 2,133,061 peaks: scipy    0.185 s, installed   0.2804 s,     0.7x; identical: yes
find_peaks(x, prominence=0.5, width=2), walk 400,000 samples: scipy    0.134 s, installed   0.0421 s,     3.2x; 28,600 peaks; peaks and 7 property arrays identical: yes
RESULT: all identical; total wall time 32.6 s
```

Linux A run 1 printed:

```
peakprom 0.1.0 | scipy 1.18.1 | numpy 2.5.2 | Python 3.12.15 | Linux x86_64
ramp    100,000 samples    10,000 peaks: scipy    0.288 s, installed   0.0040 s,    71.3x; identical: yes
ramp    200,000 samples    20,000 peaks: scipy    1.150 s, installed   0.0089 s,   128.4x; identical: yes
ramp    400,000 samples    40,000 peaks: scipy    4.678 s, installed   0.0198 s,   235.8x; identical: yes
ramp    800,000 samples    80,000 peaks: scipy   18.626 s, installed   0.0417 s,   446.3x; identical: yes
walk    400,000 samples   100,292 peaks: scipy    0.120 s, installed   0.0279 s,     4.3x; identical: yes
walk  1,600,000 samples   400,309 peaks: scipy    0.656 s, installed   0.1337 s,     4.9x; identical: yes
walk  6,400,000 samples 1,600,891 peaks: scipy    4.796 s, installed   0.6478 s,     7.4x; identical: yes
noise   400,000 samples   133,358 peaks: scipy    0.009 s, installed   0.0108 s,     0.9x; identical: yes
noise 1,600,000 samples   533,214 peaks: scipy    0.043 s, installed   0.0515 s,     0.8x; identical: yes
noise 6,400,000 samples 2,133,061 peaks: scipy    0.163 s, installed   0.2096 s,     0.8x; identical: yes
find_peaks(x, prominence=0.5, width=2), walk 400,000 samples: scipy    0.128 s, installed   0.0324 s,     4.0x; 28,600 peaks; peaks and 7 property arrays identical: yes
RESULT: all identical; total wall time 32.5 s
```

Linux B run 1 printed:

```
peakprom 0.1.0 | scipy 1.17.1 | numpy 2.4.6 | Python 3.11.17 | Linux x86_64
ramp    100,000 samples    10,000 peaks: scipy    0.289 s, installed   0.0052 s,    55.9x; identical: yes
ramp    200,000 samples    20,000 peaks: scipy    1.154 s, installed   0.0116 s,    99.1x; identical: yes
ramp    400,000 samples    40,000 peaks: scipy    4.613 s, installed   0.0207 s,   222.9x; identical: yes
ramp    800,000 samples    80,000 peaks: scipy   18.772 s, installed   0.0461 s,   407.1x; identical: yes
walk    400,000 samples   100,292 peaks: scipy    0.123 s, installed   0.0274 s,     4.5x; identical: yes
walk  1,600,000 samples   400,309 peaks: scipy    0.667 s, installed   0.1456 s,     4.6x; identical: yes
walk  6,400,000 samples 1,600,891 peaks: scipy    5.659 s, installed   0.7527 s,     7.5x; identical: yes
noise   400,000 samples   133,358 peaks: scipy    0.009 s, installed   0.0128 s,     0.7x; identical: yes
noise 1,600,000 samples   533,214 peaks: scipy    0.049 s, installed   0.0570 s,     0.9x; identical: yes
noise 6,400,000 samples 2,133,061 peaks: scipy    0.200 s, installed   0.3642 s,     0.5x; identical: yes
find_peaks(x, prominence=0.5, width=2), walk 400,000 samples: scipy    0.158 s, installed   0.0424 s,     3.7x; 28,600 peaks; peaks and 7 property arrays identical: yes
RESULT: all identical; total wall time 33.9 s
```

All runs (same command; seconds are SciPy / installed):

| case | Windows 1 | Windows 2 | Windows 3 | Linux A 1 | Linux A 2 | Linux B 1 | Linux B 2 |
|---|---|---|---|---|---|---|---|
| ramp 100,000 | 0.290 / 0.0053, 54.3x | 0.291 / 0.0057, 51.2x | 0.280 / 0.0058, 47.9x | 0.288 / 0.0040, 71.3x | 0.288 / 0.0047, 61.7x | 0.289 / 0.0052, 55.9x | 0.355 / 0.0082, 43.0x |
| ramp 200,000 | 1.160 / 0.0103, 112.3x | 1.136 / 0.0114, 99.6x | 1.155 / 0.0117, 98.8x | 1.150 / 0.0089, 128.4x | 1.174 / 0.0106, 111.2x | 1.154 / 0.0116, 99.1x | 1.476 / 0.0126, 117.1x |
| ramp 400,000 | 4.541 / 0.0217, 209.6x | 4.583 / 0.0220, 208.4x | 4.609 / 0.0215, 214.0x | 4.678 / 0.0198, 235.8x | 4.593 / 0.0206, 223.4x | 4.613 / 0.0207, 222.9x | 6.070 / 0.0327, 185.8x |
| ramp 800,000 | 18.339 / 0.0499, 367.8x | 18.499 / 0.0604, 306.4x | 18.327 / 0.0541, 338.7x | 18.626 / 0.0417, 446.3x | 18.509 / 0.0428, 432.1x | 18.772 / 0.0461, 407.1x | 24.187 / 0.0470, 514.1x |
| walk 400,000 | 0.121 / 0.0327, 3.7x | 0.126 / 0.0339, 3.7x | 0.119 / 0.0331, 3.6x | 0.120 / 0.0279, 4.3x | 0.121 / 0.0247, 4.9x | 0.123 / 0.0274, 4.5x | 0.132 / 0.0276, 4.8x |
| walk 1,600,000 | 0.656 / 0.1663, 3.9x | 0.663 / 0.1621, 4.1x | 0.654 / 0.1629, 4.0x | 0.656 / 0.1337, 4.9x | 0.665 / 0.1335, 5.0x | 0.667 / 0.1456, 4.6x | 0.717 / 0.1466, 4.9x |
| walk 6,400,000 | 4.841 / 0.8586, 5.6x | 4.891 / 0.7840, 6.2x | 4.815 / 0.7753, 6.2x | 4.796 / 0.6478, 7.4x | 4.849 / 0.6768, 7.2x | 5.659 / 0.7527, 7.5x | 5.188 / 0.6581, 7.9x |
| noise 400,000 | 0.009 / 0.0177, 0.5x | 0.010 / 0.0184, 0.5x | 0.010 / 0.0182, 0.6x | 0.009 / 0.0108, 0.9x | 0.010 / 0.0111, 0.9x | 0.009 / 0.0128, 0.7x | 0.010 / 0.0124, 0.8x |
| noise 1,600,000 | 0.040 / 0.0686, 0.6x | 0.044 / 0.0704, 0.6x | 0.043 / 0.0683, 0.6x | 0.043 / 0.0515, 0.8x | 0.041 / 0.0482, 0.8x | 0.049 / 0.0570, 0.9x | 0.044 / 0.0556, 0.8x |
| noise 6,400,000 | 0.185 / 0.2804, 0.7x | 0.178 / 0.2781, 0.6x | 0.168 / 0.2718, 0.6x | 0.163 / 0.2096, 0.8x | 0.169 / 0.2357, 0.7x | 0.200 / 0.3642, 0.5x | 0.175 / 0.2158, 0.8x |
| find_peaks | 0.134 / 0.0421, 3.2x | 0.131 / 0.0407, 3.2x | 0.132 / 0.0400, 3.3x | 0.128 / 0.0324, 4.0x | 0.132 / 0.0384, 3.4x | 0.158 / 0.0424, 3.7x | 0.132 / 0.0344, 3.8x |
| wall s | 32.6 | 32.8 | 32.5 | 32.5 | 32.5 | 33.9 | 40.6 |

## Why

For every peak, SciPy's `_peak_prominences` (a compiled loop behind `peak_prominences`, `peak_widths` and
`find_peaks(prominence=..., width=...)`) walks left and right from the peak until it meets a higher sample, keeping
the lowest sample it passed on each side. On a signal that rises, every peak's left walk goes back to the start of
the signal, so n samples cost time proportional to n squared: in Windows run 1, 8 times the samples of the ramp
took 63.2 times as long with SciPy. A random walk has long walks too (the 6,400,000-sample walk: 4.841 s); white
noise does not, and SciPy's loop is fast on it.

## Usage

```python
import peakprom
peakprom.install()   # scipy.signal.peak_prominences, peak_widths and find_peaks use peakprom from now on
```

A longer example:

```python
import numpy as np
import scipy.signal
import peakprom

x = np.array([0.0, 2.0, 1.0, 3.0, 0.0, 1.0, 0.5])
prom, left, right = peakprom.peak_prominences(x, [1, 3, 5])     # works without install()
print(prom.tolist(), left.tolist(), right.tolist())           # [1.0, 3.0, 0.5] [0, 0, 4] [2, 4, 6]

peakprom.install()                      # runs its self-test first; patches only if all is the same
print(peakprom.is_installed())          # True
t = np.arange(200_000, dtype=np.float64)
ramp = 1e-3 * t + np.sin(2 * np.pi * t / 10)
peakprom.reset_stats()
peaks, props = scipy.signal.find_peaks(ramp, prominence=1)
print(len(peaks), props["left_bases"][:3].tolist())          # 19999 [7, 7, 7]
print(peakprom.STATS["calls_trees"])    # 1
peakprom.uninstall()                    # SciPy's own function is back
print(peakprom.is_installed())          # False

with peakprom.patched():                # installed inside the block only
    print(peakprom.is_installed())      # True
print(peakprom.is_installed())          # False
```

`install()` replaces one name, `_peak_prominences`, in the module `scipy.signal._peak_finding`, where
`peak_prominences`, `peak_widths` and `find_peaks` look it up. Nothing else in SciPy is touched, nothing is patched
at import and nothing is written to disk. Calling `install()` twice does nothing; `uninstall()` puts SciPy's own
function back. `peakprom.STATS` counts the calls and peaks each route answered (`peakprom.reset_stats()` sets the
counts to 0).

## How it works, and why the arrays are the same

SciPy's loop, for a peak `p` with value `v = x[p]`, walks left while the sample is `<= v` (inside the window
`wlen` if one is given), keeps the lowest sample, and moves the base only when a sample is strictly lower; so the
left base is the lowest sample of the walked range nearest to the peak, and the walk stops at the first sample
that is higher or NaN. The same on the right; the prominence is `v - max(left minimum, right minimum)`.

peakprom finds the same stop, minimum and base for each peak with two binary trees over the signal, one holding
maxima (a NaN wins) and one holding minima (a NaN is ignored). From the peak it climbs the maximum tree to the
first node that holds a sample failing `<= v` and descends to that sample: that is the stop. The nodes passed on
the way hold exactly the walked samples; their minima are compared in the order SciPy's loop would meet them,
with the same strict `<`, and the base is the nearest leaf with that minimum inside the node kept. Each step is
`O(log n)` per peak and is done for all peaks at once with numpy, so the work is `O((n + number of peaks) log n)`.
The arrays come out byte for byte the same because every value returned is a sample of `x` picked by the same
comparisons, and the one subtraction is the same subtraction. This method (nearest higher sample, range minimum)
is textbook material; what peakprom adds is a drop-in that returns SciPy's exact arrays, warning and exceptions.

The route is **detect and fall back**. Each peak goes one of three ways:

1. **SciPy's own loop**, for peaks whose walks are provably short and whose prominence provably is not 0 (so the
   loop cannot warn): both neighbours lower, checked with the loop's own subtraction `v - x[p - 1] > 0`, and on
   each side the window or the signal ends within 1,024 samples, or the neighbouring block of 512 samples holds a
   sample that stops the walk (its block maximum). Such a walk passes at most 1,024 samples on each side. Peaks
   that cannot have a prominence of 0 but may have long walks also go there when, together, their walks cannot pass
   more than 1,048,576 samples (each counted as the whole signal or window, both sides).
2. **The dense route**, for the other peaks when there are few: a table of those peaks by all samples (at most
   262,144 cells) in which the same stops, minima and bases are found with numpy.
3. **The trees**, for the rest.

Calls of `_peak_prominences` with arguments other than the ones SciPy's wrappers pass (an exact `float64` array,
an exact `intp` array, an integer `wlen`) go to SciPy's function as they are. The PeakPropertyWarning "some peaks
have a prominence of 0" is issued once per call when any prominence is 0, as SciPy issues it, naming the same file
and line; the ValueError for an invalid peak names the first invalid peak in array order, with SciPy's message.

**Self-test.** `install()` refuses (`UntestedVersionError`) on a SciPy version other than 1.18.1 or 1.17.1 unless
`install(allow_untested_version=True)` is given, which also issues a `RuntimeWarning`. It refuses
(`PatchConflictError`) if `_peak_prominences` is not SciPy's own function at that moment (other code replaced it).
At the first `install()` of a process it compares peakprom with SciPy's function on 300 random signals (small
integers for ties and plateaus, with NaN, infinities and signed zeros, and longer ones with a trend), each call
made with the automatic route and with every peak sent to the dense route and to the trees; on any difference it
raises `peakprom.SelfTestError` and patches nothing.

## Limits

- **Two SciPy versions.** Tested with SciPy 1.18.1 on Python 3.13.15 (Windows AMD64) and on Python 3.12.15 (one
  Linux container), and with SciPy 1.17.1 on Python 3.11.17 (another Linux container); nothing was run on macOS,
  on 32-bit Python, or on other Python or SciPy versions. `install()` refuses other SciPy versions unless told
  otherwise (above). `peakprom.peak_prominences` does not check the version: it uses SciPy's own argument helpers
  and loop, and has only been tested with these two versions.
- **A patch, not a fix in SciPy.** `install()` replaces a private name inside SciPy while the program runs, which
  is why it is tied to the SciPy versions above. The natural home for this search is SciPy's own compiled loop:
  written there it would need no patching and would not pay numpy's fixed costs on small calls and on noise.
- **Synthetic signals only.** Every timing above is of a ramp, a random walk or white noise made by the command.
  No recorded data was measured.
- **Where there is nothing to gain.** On white noise the walks are short and SciPy's loop is fast; peakprom's
  checks and the few long walks sent to the trees cost more than they save: in the 7 runs above the installed call
  took 0.5x to 0.9x of SciPy's speed on noise (for example 0.185 s with SciPy and 0.2804 s installed for 6,400,000
  samples in Windows run 1). Small calls pay numpy's fixed costs. In one separate set of timings on the Windows PC
  (SciPy 1.18.1, the middle of 21 rounds of 200 calls each way, peaks from `find_peaks`): noise of 100 samples 2.6
  us with SciPy and 11.9 us installed; noise of 1,000 samples 9.4 us and 20.7 us; ramp of 1,000 samples 31.1 us and
  45.8 us; noise of 10,000 samples 162.9 us and 219.4 us; walk of 10,000 samples 659.4 us and 1220.5 us; ramp of
  10,000 samples 2856.5 us and 797.3 us.
- **What goes to SciPy's own loop:** the peaks of route 1 above, whole calls in which every peak is such a peak
  (then SciPy's function answers the call), calls without peaks, and calls with unusual arguments (above). No
  corner is sent to SciPy's loop because it could not be matched: NaN (a NaN stops a walk; a NaN peak walks
  nowhere), infinities, signed zeros (which of two equal minima is kept, and the sign of a zero prominence),
  subnormal numbers, plateaus, peaks that are not maxima, duplicate and unsorted peaks and every form of `wlen` are
  handled by the dense route and the trees, and the tests force every peak through each route.
- **Warnings and exceptions point at other code lines in two cases.** A call passed to SciPy's function because of
  unusual arguments warns from one frame deeper (the line that called `_peak_prominences`, not the line above
  it). The ValueError for an invalid peak is raised from peakprom's code, so its traceback differs; type and
  message are SciPy's.
- **Floating-point settings.** peakprom's numpy code runs with numpy's floating-point error handling switched off
  (SciPy's compiled loop does not report `inf - inf` either), whatever `np.seterr` says.
- **Memory.** The trees are two arrays of 2 * 2^k numbers (2^k the first power of two not below n): for 6,400,000
  samples 2 x 134 MB. The 6,400,000-sample lines ran inside the 3 GB memory limit of the Linux containers.
- **Threads.** `install()` and `uninstall()` take a lock and patch SciPy for the whole process. The counters in
  `peakprom.STATS` are not made thread-safe. The self-test of the first `install()` records warnings with
  `warnings.catch_warnings`, which is not thread-safe.
- **One loop only.** `peak_widths`' own loop, `find_peaks`' other steps and `find_peaks_cwt` cost what they cost.

## How it is tested

SciPy's own function is the truth: the tests keep their own reference to it, taken from SciPy's compiled module,
which `install()` does not touch. `python -m unittest discover tests` runs 45 tests. Among them:

- 4,000 small random signals of up to 60 samples (small integers, plateaus, trends with ties, and NaN with and
  without payload or sign, infinities, signed zeros, subnormal and the largest numbers mixed in), each with any
  peak indices (duplicates, unsorted, not maxima, sometimes invalid) and every shape of `wlen` (none, 0 to 11, the
  length of the signal, twice that plus one, 2^40, the largest and smallest intp), each called with SciPy's
  function, with the automatic route and with every peak forced to SciPy's loop, to the dense route and to the
  trees. Arrays are compared by type, dtype, shape, contiguity and bytes; exceptions by type and message; warnings
  by category, message, file and line.
- 60 longer signals of 3,000 to 40,000 samples (ramps rising and falling, random walks, rounded walks, a trend with
  plateaus, small random integers, with special values mixed in) with peaks from `find_peaks` or any indices and
  windows from 3 to three times the signal, the automatic route and the trees; 300 signals of 500 to 3,000 samples
  through every route; a check of which route answers which case; named corners.
- The tree searches against plain loops on 300 random signals.
- `scipy.signal.peak_prominences`, `peak_widths` and `peakprom.peak_prominences` on 600 random signals with `wlen`
  given as None, integers and floats, and on lists, tuples, `float32`, integer, read-only and non-contiguous
  signals, empty and invalid peaks and bad `wlen` values, with and without `install()`; `find_peaks` with
  prominence and width conditions on 40 longer signals, with and without `install()`, all arrays by bytes; one
  200,000-sample walk end to end.
- `install()`, `uninstall()`, `patched()`, refusals, the self-test (and that it refuses to patch when a result is
  altered on purpose), the counters.
- The command in `--quick` mode, including both exit codes; every code block of this README; and the figures in
  this README against each other and against what the command prints.

## Related work

- SciPy's own documentation of `peak_prominences` says: "Searching for the peak's bases can be slow for large `x`
  with periodic behavior because large chunks or even the full signal need to be evaluated for the first
  algorithmic step." It offers `wlen`, a window that "can shorten the calculation time"; a window changes the
  result for peaks whose bases lie outside it.
- SciPy 1.18.1 (August 2026) was the latest release on 14 Dec 2026, and the file with this loop on SciPy's main
  branch was identical to it.
- CuPy documents a GPU version of the same function (documentation seen, not run).
- Persistence1D (C++/Python) computes the persistence of extrema, a related but different quantity.
- Searches on 14 Dec 2026 of SciPy's issue tracker, of GitHub issues, pull requests and repositories, and of
  StackOverflow found no report of this as a fault and no faster drop-in for SciPy's function. **Not checked:**
  mailing lists and forums, and what MATLAB, Julia or R packages do. Two web searches ran with several search
  engines failing.
- The method itself (nearest higher sample, range minimum) is textbook material.

## License

Apache-2.0. See `LICENSE`.
