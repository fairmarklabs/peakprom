"""peakprom: scipy.signal.peak_prominences without the long walks, with the same arrays.

SciPy's `_peak_prominences` walks from every peak to the nearest higher sample on each side; on signals with a trend
those walks are long and the time grows with the square of the length. peakprom answers the same question with
two binary trees for the peaks whose walks may be long, and leaves the other peaks to SciPy's own loop (see README).
Nothing is patched at import.

    import peakprom
    peakprom.install()              # or: with peakprom.patched(): ...
    scipy.signal.find_peaks(x, prominence=1)    # as before
"""
import contextlib
import threading
import warnings

import scipy
from scipy.signal import _peak_finding

from . import _core, _selftest
from ._core import STATS, PeakPropertyWarning, reset_stats

__version__ = "0.1.0"
__all__ = ["peak_prominences", "install", "uninstall", "is_installed", "patched", "STATS", "reset_stats",
           "TESTED_SCIPY", "UntestedVersionError", "SelfTestError", "PatchConflictError", "PeakPropertyWarning"]

TESTED_SCIPY = ("1.18.1", "1.17.1")
_lock = threading.RLock()
_passed = []        # non-empty once the full self-test has passed in this process


class UntestedVersionError(RuntimeError):
    """install() was called with a SciPy version peakprom was not tested with; nothing was patched."""


class SelfTestError(RuntimeError):
    """install() compared peakprom with SciPy's own function and found a difference; nothing was patched."""


class PatchConflictError(RuntimeError):
    """scipy.signal._peak_finding._peak_prominences is neither SciPy's function nor peakprom's; nothing was patched."""


def peak_prominences(x, peaks, wlen=None):
    """Same arguments, results, exceptions and warnings as scipy.signal.peak_prominences (works without install()).

    The arguments are converted by SciPy's own helpers, exactly as scipy.signal.peak_prominences converts them.
    """
    x = _peak_finding._arg_x_as_expected(x)
    peaks = _peak_finding._arg_peaks_as_expected(peaks)
    wlen = _peak_finding._arg_wlen_as_expected(wlen)
    return _core._peak_prominences(x, peaks, wlen)


def is_installed():
    """True when scipy.signal's peak functions use peakprom."""
    return _peak_finding.__dict__.get("_peak_prominences") is _core._peak_prominences


def install(allow_untested_version=False):
    """Make scipy.signal.peak_prominences, peak_widths and find_peaks use peakprom, in this process only.

    Replaces the name `_peak_prominences` in scipy.signal._peak_finding (the module those three functions look it up
    in). Refuses with UntestedVersionError on a SciPy version not in TESTED_SCIPY unless allow_untested_version=True
    (then a RuntimeWarning); with PatchConflictError if the name is not SciPy's own function at that moment. The
    first call in a process compares peakprom with SciPy's function on random signals first and raises
    SelfTestError, patching nothing, on any difference. Calling it again when installed does nothing.
    """
    with _lock:
        if is_installed():
            return
        if scipy.__version__ not in TESTED_SCIPY:
            if not allow_untested_version:
                raise UntestedVersionError(
                    f"peakprom was tested with scipy {' and '.join(TESTED_SCIPY)}, this is scipy {scipy.__version__}; "
                    f"nothing was patched (install(allow_untested_version=True) to try anyway)")
            warnings.warn(f"peakprom: scipy {scipy.__version__} is not a tested version "
                          f"({', '.join(TESTED_SCIPY)}); patching after the self-test", RuntimeWarning, stacklevel=2)
        current = _peak_finding.__dict__.get("_peak_prominences")
        if current is not _core.ORIGINAL:
            raise PatchConflictError("scipy.signal._peak_finding._peak_prominences is not SciPy's own function "
                                     "(other code has replaced it); peakprom does not patch over it")
        if not _passed:
            diffs = _selftest.differences()
            if diffs:
                raise SelfTestError(f"peakprom differs from SciPy's _peak_prominences in {len(diffs)} checks "
                                    f"(first: {diffs[0]}); nothing was patched")
            _passed.append(True)
        _peak_finding._peak_prominences = _core._peak_prominences


def uninstall():
    """Put SciPy's own function back. Does nothing if peakprom is not installed (also if other code replaced it)."""
    with _lock:
        if is_installed():
            _peak_finding._peak_prominences = _core.ORIGINAL


@contextlib.contextmanager
def patched(allow_untested_version=False):
    """``with peakprom.patched(): ...`` installs peakprom for the block and restores the previous state after it."""
    with _lock:
        was = is_installed()
        install(allow_untested_version)
    try:
        yield
    finally:
        if not was:
            uninstall()
