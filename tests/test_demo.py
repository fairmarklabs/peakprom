"""The command in --quick mode: what it prints, its exit codes, its arguments."""
import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

import reference  # noqa: F401  (puts the tree root on sys.path)
import peakprom
from peakprom import _core, demo

ROOT = reference.ROOT
LINE = (r"\n(ramp|walk|noise) +[\d,]+ samples +[\d,]+ peaks: scipy +[\d.]+ s, installed +[\d.]+ s, +[\d.]+x; "
        r"identical: yes")


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = demo.main(argv)
    return code, buf.getvalue()


class Demo(unittest.TestCase):
    def tearDown(self):
        peakprom.uninstall()

    def test_quick_run_passes_and_prints_every_line(self):
        code, out = run(["--quick"])
        self.assertEqual(code, 0, out)
        lines = out.splitlines()
        self.assertRegex(lines[0], r"^peakprom 0\.1\.0 \| scipy \S+ \| numpy \S+ \| Python \S+ \| \S+ \S+$")
        self.assertEqual(len(lines), 2 + sum(len(s) for _, s in demo.QUICK_CASES) + 1)
        for kind, sizes in demo.QUICK_CASES:
            for n in sizes:
                self.assertRegex(out, f"\n{kind} +{n:,} samples")
        self.assertEqual(len(__import__("re").findall(LINE, out)), sum(len(s) for _, s in demo.QUICK_CASES))
        self.assertRegex(lines[-2], r"^find_peaks\(x, prominence=0\.5, width=2\), walk 20,000 samples: scipy +[\d.]+ s, "
                                    r"installed +[\d.]+ s, +[\d.]+x; [\d,]+ peaks; peaks and 7 property arrays "
                                    r"identical: yes$")
        self.assertRegex(lines[-1], r"^RESULT: all identical; total wall time [\d.]+ s$")
        self.assertFalse(peakprom.is_installed())

    def test_exit_code_1_when_an_array_differs(self):
        real = _core.compute

        def altered(x, peaks, wlen, route=None):
            prom, left, right, zero = real(x, peaks, wlen, route)
            right = right.copy()
            right[-1:] -= 1
            return prom, left, right, zero
        with mock.patch.object(_core, "compute", altered), mock.patch.object(peakprom, "_passed", [True]):
            code, out = run(["--quick"])
        self.assertEqual(code, 1)
        self.assertIn("identical: NO", out)
        self.assertEqual(out.splitlines()[-1], "RESULT: DIFFERENCE FOUND")

    def test_keeps_an_existing_install(self):
        peakprom.install()
        code, _ = run(["--quick"])
        self.assertEqual(code, 0)
        self.assertTrue(peakprom.is_installed())

    def test_signals_and_sizes_as_stated(self):
        self.assertEqual(demo.CASES, (("ramp", (100_000, 200_000, 400_000, 800_000)),
                                      ("walk", (400_000, 1_600_000, 6_400_000)),
                                      ("noise", (400_000, 1_600_000, 6_400_000))))
        self.assertEqual((demo.END_TO_END, demo.SEED, demo.FIND_PEAKS_ARGS),
                         (400_000, 20261214, {"prominence": 0.5, "width": 2}))
        t = np.arange(50, dtype=np.float64)
        self.assertEqual(demo.make_signal("ramp", 50).tobytes(), (1e-3 * t + np.sin(2 * np.pi * t / 10)).tobytes())
        rng = np.random.default_rng(20261214)
        self.assertEqual(demo.make_signal("walk", 50).tobytes(), np.cumsum(rng.standard_normal(50)).tobytes())
        rng = np.random.default_rng(20261214)
        self.assertEqual(demo.make_signal("noise", 50).tobytes(), rng.standard_normal(50).tobytes())

    def test_bad_arguments(self):
        self.assertFalse(demo.parse_args([]).quick)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            demo.parse_args(["--nope"])

    def test_runs_as_a_module(self):
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
        p = subprocess.run([sys.executable, "-m", "peakprom.demo", "--quick"], capture_output=True, text=True,
                           env=env, cwd=ROOT, timeout=600)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("RESULT: all identical", p.stdout)


if __name__ == "__main__":
    unittest.main()
