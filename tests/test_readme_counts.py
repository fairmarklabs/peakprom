"""The counts and figures README.md states are checked here: counts against the constants of the code and tests,
measured figures against each other (table, quoted runs, sentences) and against the format the command prints."""
import contextlib
import inspect
import io
import os
import re
import unittest

import reference  # noqa: F401  (puts the tree root on sys.path)
import peakprom
from peakprom import _core, _selftest, demo
import test_exactness
import test_trees
import test_wrappers

with open(os.path.join(reference.ROOT, "README.md"), encoding="utf-8") as _f:
    RAW = _f.read()
TEXT = re.sub(r"\s+", " ", RAW)                       # one line: sentences may wrap anywhere
SYSTEMS = ("Windows", "Linux A", "Linux B")


def find(pattern, text=TEXT):
    m = re.search(pattern, text)
    assert m is not None, f"README no longer contains {pattern!r}"
    return m.groups()


def num(s):
    return int(s.replace(",", ""))


def quoted(after):
    blocks = re.findall(re.escape(after) + r"\n\n```\n(.*?)```", RAW, re.S)
    assert len(blocks) == 1, after
    return blocks[0].rstrip("\n").split("\n")


CELL = r"([\d.]+) / ([\d.]+), ([\d.]+)x"


def table():
    """(columns as [(system, run)], {case: [(a, b, ratio) per column]}, [wall per column])"""
    head = re.search(r"^\| case \| (.*) \|$", RAW, re.M).group(1).split(" | ")
    cols = [(" ".join(h.split()[:-1]), int(h.split()[-1])) for h in head]
    rows = {}
    for m in re.finditer(r"^\| ((?:ramp|walk|noise) [\d,]+|find_peaks) \| (.*) \|$", RAW, re.M):
        cells = m.group(2).split(" | ")
        rows[m.group(1)] = [tuple(float(v) for v in re.fullmatch(CELL, c).groups()) for c in cells]
    wall = [float(v) for v in re.search(r"^\| wall s \| (.*) \|$", RAW, re.M).group(1).split(" | ")]
    return cols, rows, wall


def col(cols, system, run=1):
    return cols.index((system, run))


class Figures(unittest.TestCase):
    def test_table_is_complete_and_ratios_match_the_seconds(self):
        cols, rows, wall = table()
        self.assertEqual(cols, [("Windows", 1), ("Windows", 2), ("Windows", 3), ("Linux A", 1), ("Linux A", 2),
                                ("Linux B", 1), ("Linux B", 2)])
        cases = [f"{k} {n:,}" for k, sizes in demo.CASES for n in sizes] + ["find_peaks"]
        self.assertEqual(list(rows), cases)
        self.assertEqual(len(wall), len(cols))
        for case, cells in rows.items():
            self.assertEqual(len(cells), len(cols))
            for (a, b, ratio) in cells:
                with self.subTest(case=case, a=a, b=b):     # a printed to 3 decimals, b to 4, ratio to 1
                    lo, hi = max(a - 5e-4, 0) / (b + 5e-5), (a + 5e-4) / (b - 5e-5)
                    self.assertTrue(lo - 0.05 <= ratio <= hi + 0.05)

    def test_headline_sentences(self):
        cols, rows, wall = table()
        w1 = col(cols, "Windows")
        a, v, b, n, systems, lo, hi = find(
            r"`scipy\.signal\.peak_prominences` on an 800,000-sample signal with a trend took ([\d.]+) s with SciPy "
            r"(\S+) and ([\d.]+) s after `peakprom\.install\(\)` in run 1 on one Windows PC; the (\d+) runs of the "
            r"command on (\w+) systems gave ([\d.]+)x to ([\d.]+)x at that size\.")
        self.assertEqual((float(a), float(b)), rows["ramp 800,000"][w1][:2])
        self.assertEqual(v, "1.18.1")
        self.assertEqual((int(n), systems), (len(cols), "three"))
        self.assertEqual((float(lo), float(hi)), (min(c[2] for c in rows["ramp 800,000"]),
                                                  max(c[2] for c in rows["ramp 800,000"])))
        nlo, nhi = find(r"On white noise, where SciPy's loop is already fast, the 7 runs gave ([\d.]+)x to ([\d.]+)x")
        noise = [c[2] for case, cells in rows.items() if case.startswith("noise") for c in cells]
        self.assertEqual((float(nlo), float(nhi)), (min(noise), max(noise)))
        self.assertIn(f"in the 7 runs above the installed call took {nlo}x to {nhi}x of SciPy's speed on noise", TEXT)
        w_lo, w_hi, k = find(r"python -m peakprom\.demo # ([\d.]+) to ([\d.]+) s in the (\d+) Windows runs below")
        win = [wall[i] for i, c in enumerate(cols) if c[0] == "Windows"]
        self.assertEqual((float(w_lo), float(w_hi), int(k)), (min(win), max(win), len(win)))
        g, = find(r"in Windows run 1, 8 times the samples of the ramp took ([\d.]+) times as long with SciPy")
        self.assertEqual(float(g), round(rows["ramp 800,000"][w1][0] / rows["ramp 100,000"][w1][0], 1))
        s, = find(r"\(the 6,400,000-sample walk: ([\d.]+) s\)")
        self.assertEqual(float(s), rows["walk 6,400,000"][w1][0])
        a, b = find(r"for example ([\d.]+) s with SciPy and ([\d.]+) s installed for 6,400,000 samples in Windows run 1")
        self.assertEqual((float(a), float(b)), rows["noise 6,400,000"][w1][:2])

    def test_quoted_runs_are_run_1_of_their_system(self):
        cols, rows, wall = table()
        for system in SYSTEMS:
            block = quoted(f"{system} run 1 printed:")
            c = col(cols, system)
            body = [x for x in block[1:-1]]
            for (case, cells), line in zip(rows.items(), body):
                a, b, ratio = cells[c]
                if case == "find_peaks":
                    self.assertIn(f"scipy {a:8.3f} s, installed {b:8.4f} s, {ratio:7.1f}x;", line)
                else:
                    kind, n = case.split()
                    self.assertTrue(line.startswith(f"{kind:<5} {n:>9} samples"), line)
                    self.assertTrue(line.endswith(f"scipy {a:8.3f} s, installed {b:8.4f} s, {ratio:7.1f}x; "
                                                  f"identical: yes"), line)
            self.assertEqual(len(body), len(rows))
            self.assertEqual(block[-1], f"RESULT: all identical; total wall time {wall[c]} s")

    def test_versions(self):
        heads = {s: quoted(f"{s} run 1 printed:")[0] for s in SYSTEMS}
        py_w, sp_w, np_w = find(r"Measured with Python (\S+), SciPy (\S+) and numpy (\S+) on one Windows PC")
        py_a, sp_a, np_a = find(r"Linux A with Python (\S+), SciPy (\S+) and numpy (\S+),")
        py_b, sp_b, np_b = find(r"Linux B with Python (\S+), SciPy (\S+) and numpy (\S+);")
        v = peakprom.__version__
        self.assertEqual(heads["Windows"], f"peakprom {v} | scipy {sp_w} | numpy {np_w} | Python {py_w} | Windows AMD64")
        self.assertEqual(heads["Linux A"], f"peakprom {v} | scipy {sp_a} | numpy {np_a} | Python {py_a} | Linux x86_64")
        self.assertEqual(heads["Linux B"], f"peakprom {v} | scipy {sp_b} | numpy {np_b} | Python {py_b} | Linux x86_64")
        self.assertEqual({sp_w, sp_a, sp_b}, set(peakprom.TESTED_SCIPY))
        self.assertIn(f"Tested with SciPy {sp_w} on Python {py_w} (Windows AMD64) and on Python {py_a} (one Linux "
                      f"container), and with SciPy {sp_b} on Python {py_b} (another Linux container)", TEXT)
        self.assertIn("on a SciPy version other than {} or {}".format(*peakprom.TESTED_SCIPY), TEXT)
        self.assertEqual(set(re.findall(r"SciPy (\d+\.\d+\.\d+)\b", TEXT)), set(peakprom.TESTED_SCIPY))

    def test_every_quoted_line_has_the_command_format(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(demo.main(["--quick"]), 0)
        printed = {self.shape(x) for x in buf.getvalue().splitlines()}
        for system in SYSTEMS:
            for line in quoted(f"{system} run 1 printed:"):
                with self.subTest(line=line):
                    self.assertIn(self.shape(line), printed)

    @staticmethod
    def shape(line):
        if line.startswith("peakprom ") and "| scipy" in line:
            return "VERSIONS"
        return re.sub(r"\s+", " ", re.sub(r"[\d,]+(\.\d+)?", "#", line)).strip()

    def test_command_as_described(self):
        self.assertIn("a ramp `1e-3 * t + sin(2 * pi * t / 10)` of 100,000, 200,000, 400,000 and 800,000 samples, a "
                      "random walk `cumsum(standard normal)` and white noise `standard normal` of 400,000, 1,600,000 "
                      "and 6,400,000 samples each (random signals from `numpy.random.default_rng(20261214)`)", TEXT)
        self.assertEqual(demo.CASES, (("ramp", (100_000, 200_000, 400_000, 800_000)),
                                      ("walk", (400_000, 1_600_000, 6_400_000)),
                                      ("noise", (400_000, 1_600_000, 6_400_000))))
        self.assertEqual(demo.SEED, 20261214)
        self.assertIn("`scipy.signal.find_peaks(x, prominence=0.5, width=2)` on the 400,000-sample walk", TEXT)
        self.assertEqual((demo.FIND_PEAKS_ARGS, demo.END_TO_END), ({"prominence": 0.5, "width": 2}, 400_000))

    def test_small_call_timings_are_well_formed(self):
        part = find(r"In one separate set of timings on the Windows PC \(SciPy (\S+), the middle of (\d+) rounds of "
                    r"(\d+) calls each way, peaks from `find_peaks`\): (.*?)\.(?: \S| $)")
        self.assertEqual(part[0], "1.18.1")
        pairs = re.findall(r"(noise|walk|ramp) of ([\d,]+) samples ([\d.]+) us(?: with SciPy)? and ([\d.]+) us",
                           part[3])
        self.assertEqual([(k, num(n)) for k, n, _, _ in pairs],
                         [("noise", 100), ("noise", 1000), ("ramp", 1000), ("noise", 10000), ("walk", 10000),
                          ("ramp", 10000)])


class Counts(unittest.TestCase):
    def test_number_of_tests(self):
        n, = find(r"runs (\d+) tests\. ")
        here = os.path.join(reference.ROOT, "tests")
        suite = unittest.TestLoader().discover(here, top_level_dir=here)
        self.assertEqual(int(n), suite.countTestCases())

    def test_route_constants(self):
        self.assertEqual((_core.BLOCK, 2 * _core.BLOCK, _core.LOOP_BUDGET, _core.DENSE_CELLS),
                         (512, 1024, 1_048_576, 262_144))
        self.assertIn("the window or the signal ends within 1,024 samples, or the neighbouring block of 512 samples",
                      TEXT)
        self.assertIn("Such a walk passes at most 1,024 samples on each side", TEXT)
        self.assertIn("their walks cannot pass more than 1,048,576 samples", TEXT)
        self.assertIn("(at most 262,144 cells)", TEXT)

    def test_self_test_counts(self):
        s, = find(r"compares peakprom with SciPy's function on (\d+) random signals")
        self.assertEqual(int(s), _selftest.SIGNALS)
        self.assertIn('for route in (None, "trees", "dense"):', inspect.getsource(_selftest.differences))

    def test_memory_figure(self):
        n, mb = find(r"for ([\d,]+) samples 2 x (\d+) MB")
        size = 1 << (num(n) - 1).bit_length()
        self.assertEqual(int(mb), round(2 * size * 8 / 1e6))
        self.assertIn(n, [f"{x:,}" for _, sizes in demo.CASES for x in sizes])

    def test_test_counts(self):
        a, mx = find(r"- ([\d,]+) small random signals of up to (\d+) samples")
        self.assertEqual(num(a), test_exactness.SMALL_SIGNALS)
        self.assertEqual(int(mx), inspect.signature(reference.small_signal).parameters["max_n"].default)
        self.assertIn("2^40", TEXT)
        self.assertIn("1 << 40", inspect.getsource(reference.any_wlen))
        b, lo, hi = find(r"- (\d+) longer signals of ([\d,]+) to ([\d,]+) samples")
        self.assertEqual((int(b), (num(lo), num(hi))), (test_exactness.LONG_SIGNALS, test_exactness.LONG_SIZES))
        c, lo, hi = find(r"; (\d+) signals of ([\d,]+) to ([\d,]+) samples through every route")
        self.assertEqual(int(c), test_exactness.MEDIUM_SIGNALS)
        self.assertIn(f"rng.integers({num(lo)}, {num(hi)})",
                      inspect.getsource(test_exactness.Exactness.test_medium_signals_every_route))
        d, = find(r"The tree searches against plain loops on (\d+) random signals")
        self.assertEqual(int(d), test_trees.TREE_ROUNDS)
        e, = find(r"`peakprom\.peak_prominences` on (\d+) random signals")
        self.assertEqual(int(e), test_wrappers.WRAPPER_SIGNALS)
        f, = find(r"prominence and width conditions on (\d+) longer signals")
        self.assertEqual(int(f), test_wrappers.FIND_PEAKS_SIGNALS)
        g, = find(r"one ([\d,]+)-sample walk end to end")
        self.assertIn(f"standard_normal({num(g):_})",
                      inspect.getsource(test_wrappers.Wrappers.test_end_to_end_long_walk))


if __name__ == "__main__":
    unittest.main()
