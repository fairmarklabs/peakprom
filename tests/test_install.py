"""install(), uninstall(), is_installed(), patched(): what is replaced, refusals, the self-test, the counters."""
import array
import unittest
import warnings
from unittest import mock

import numpy as np
import scipy
import scipy.signal
from scipy.signal import _peak_finding

from reference import SCIPY_OWN

import peakprom
from peakprom import _core, _selftest


class Install(unittest.TestCase):
    def setUp(self):
        peakprom.uninstall()

    def tearDown(self):
        peakprom.uninstall()
        if _peak_finding.__dict__.get("_peak_prominences") is not SCIPY_OWN:
            _peak_finding._peak_prominences = SCIPY_OWN

    def test_install_uninstall_twice(self):
        self.assertIs(_peak_finding._peak_prominences, SCIPY_OWN)
        self.assertFalse(peakprom.is_installed())
        peakprom.install()
        peakprom.install()
        self.assertTrue(peakprom.is_installed())
        self.assertIs(_peak_finding._peak_prominences, _core._peak_prominences)
        peakprom.uninstall()
        peakprom.uninstall()
        self.assertFalse(peakprom.is_installed())
        self.assertIs(_peak_finding._peak_prominences, SCIPY_OWN)

    def test_patched_restores_also_after_an_exception(self):
        with peakprom.patched():
            self.assertTrue(peakprom.is_installed())
        self.assertFalse(peakprom.is_installed())
        with self.assertRaises(KeyError), peakprom.patched():
            raise KeyError
        self.assertFalse(peakprom.is_installed())
        peakprom.install()
        with peakprom.patched():
            pass
        self.assertTrue(peakprom.is_installed())          # it was installed before the block

    def test_refuses_over_another_patch(self):
        other = lambda x, peaks, wlen: SCIPY_OWN(x, peaks, wlen)      # noqa: E731
        _peak_finding._peak_prominences = other
        with self.assertRaises(peakprom.PatchConflictError) as cm:
            peakprom.install()
        self.assertIn("not SciPy's own function", str(cm.exception))
        self.assertIs(_peak_finding._peak_prominences, other)
        peakprom.uninstall()                              # leaves the other patch alone
        self.assertIs(_peak_finding._peak_prominences, other)

    def test_untested_scipy_version(self):
        with mock.patch.object(scipy, "__version__", "9.9.9"):
            with self.assertRaises(peakprom.UntestedVersionError) as cm:
                peakprom.install()
            self.assertIn("scipy 9.9.9", str(cm.exception))
            self.assertFalse(peakprom.is_installed())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                peakprom.install(allow_untested_version=True)
            self.assertEqual([w.category for w in caught], [RuntimeWarning])
            self.assertTrue(peakprom.is_installed())

    def test_tested_versions(self):
        self.assertEqual(peakprom.TESTED_SCIPY, ("1.18.1", "1.17.1"))
        self.assertEqual(peakprom.__version__, "0.1.0")

    def test_self_test_refuses_an_altered_result(self):
        real = _core.compute

        def altered(x, peaks, wlen, route=None):
            prom, left, right, zero = real(x, peaks, wlen, route)
            if route == "trees" and left.shape[0]:
                left = left.copy()
                left[0] += 1
            return prom, left, right, zero
        with mock.patch.object(peakprom, "_passed", []), mock.patch.object(_core, "compute", altered):
            self.assertTrue(_selftest.differences())
            with self.assertRaises(peakprom.SelfTestError):
                peakprom.install()
        self.assertFalse(peakprom.is_installed())

    def test_self_test_passes_and_runs_once(self):
        self.assertEqual(_selftest.differences(), [])
        with mock.patch.object(peakprom, "_passed", []), \
                mock.patch.object(_selftest, "differences", wraps=_selftest.differences) as d:
            peakprom.install()
            peakprom.uninstall()
            peakprom.install()
        self.assertEqual(d.call_count, 1)

    def test_self_test_leaves_counters_and_warning_filters_alone(self):
        peakprom.reset_stats()
        filters = list(warnings.filters)
        _selftest.differences()
        self.assertEqual(set(peakprom.STATS.values()), {0})
        self.assertEqual(list(warnings.filters), filters)

    def test_counters_show_both_routes_and_passed_calls(self):
        peakprom.install()
        peakprom.reset_stats()
        rng = np.random.default_rng(7)
        x = np.cumsum(rng.standard_normal(50_000))
        scipy.signal.find_peaks(x, prominence=1)
        s = dict(peakprom.STATS)
        self.assertEqual(s["calls"], 1)
        self.assertEqual(s["calls_trees"], 1)
        self.assertGreater(s["peaks_trees"], 0)
        self.assertGreater(s["peaks_scipy"], 0)
        y = np.sin(np.arange(100.0))
        scipy.signal.peak_prominences(y, scipy.signal.find_peaks(y)[0])
        self.assertEqual(peakprom.STATS["calls_scipy_only"], 1)
        _peak_finding._peak_prominences(array.array("d", [0.0, 1.0, 0.0]), np.array([1], np.intp), -1)
        self.assertEqual(peakprom.STATS["calls_passed"], 1)
        self.assertEqual(peakprom.STATS["calls"], 3)

    def test_nothing_patched_at_import(self):
        import importlib
        import sys
        saved = sys.modules.pop("peakprom")
        try:
            importlib.import_module("peakprom")
            self.assertIs(_peak_finding._peak_prominences, SCIPY_OWN)
        finally:
            sys.modules["peakprom"] = saved


if __name__ == "__main__":
    unittest.main()
