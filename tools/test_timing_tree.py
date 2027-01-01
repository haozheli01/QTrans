"""Timing paths in the log and per-function totals in the JSON report."""

import unittest
from unittest.mock import patch

from qtrans.core.timing import JobTimer, _flatten, _summarize, _tree_rows, section


class TimingTreeTest(unittest.TestCase):
    def test_multiple_parents_and_failure(self):
        timer = JobTimer(None)
        with timer.active():
            with section("Driver", "first"):
                for _ in range(3):
                    with section("Electron", "solve"):
                        pass
            with self.assertRaises(ValueError), section("Driver", "second"):
                with section("Electron", "solve"):
                    raise ValueError
            with section("IO", "write"):
                pass
        self.assertEqual(timer.path, ())
        self.assertEqual(timer.records["Electron", "solve"][1], 4)
        with patch("sys.stdout") as stream:
            stream.encoding = "utf-8"
            rows = list(_tree_rows([timer.paths], 1.))
        self.assertEqual([r["calls"] for _, r in rows], [1, 3, 1, 1, 1])
        self.assertEqual([label for label, _ in rows], [
            "├─ Driver / first", "│  └─ Electron / solve",
            "├─ Driver / second", "│  └─ Electron / solve", "└─ IO / write"])

    def test_rank_local_sums_and_worker_only_child(self):
        a, b, solve, extra = ("M", "a"), ("M", "b"), ("E", "solve"), ("IO", "extra")
        paths = [{(a,): (9., 1), (a, solve): (8., 2), (b,): (2., 1), (b, solve): (1., 1)},
                 {(b,): (8., 1), (b, solve): (6., 3), (a,): (4., 1),
                  (a, solve): (2., 1), (a, extra): (1., 1)}]
        with patch("sys.stdout") as stream:
            stream.encoding = "utf-8"
            rows = list(_tree_rows(paths, 12.))
        self.assertEqual([r["max_s"] for _, r in rows], [9., 8., 1., 8., 6.])
        self.assertEqual(rows[2][0], "│  └─ IO / extra")
        self.assertEqual(rows[2][1]["participants"], 1)
        self.assertEqual(rows[2][1]["max_rank"], 1)
        flat = _summarize(map(_flatten, paths), 12.)
        solve_row = next(r for r in flat if r["function"] == "solve")
        self.assertEqual((solve_row["max_s"], solve_row["mean_s"], solve_row["calls"]),
                         (9., 8.5, 3))

    def test_ascii_terminal(self):
        paths = [{(("A", "parent"),): (1., 1)}]
        with patch("sys.stdout") as stream:
            stream.encoding = "ascii"
            label, _ = next(_tree_rows(paths, 1.))
        self.assertTrue(label.isascii())
        self.assertIn("A / parent", label)
