import json
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from mechgen import FAMILIES, FOUR, Proposal, Task, grid, pose, search


class SearchTests(unittest.TestCase):
    def test_reference_result_and_counterexample(self):
        for xy, n, m in [((82, 68), 146, 860), ((80, 71), 61, 39)]:
            t = Task(obstacle=xy)
            a = search(t, FOUR)
            b = search(t, FOUR, grid(FOUR))
            self.assertEqual((len(a.trials), len(b.trials)), (n, m))
            self.assertEqual(len(a.solutions), 1)
        winner = search(Task(), FOUR).solutions[0]
        self.assertEqual(winner.proposal.lengths, (27, 91, 65))
        self.assertAlmostEqual(winner.report.gap_mm, 2.342023, places=5)

    def test_no_solution_on_grid(self):
        run = search(Task(target=65), FOUR)
        self.assertEqual(run.reason, "exhausted")
        self.assertEqual(len(run.trials), 1331)
        self.assertFalse(run.solutions)

    def test_shared_evaluator(self):
        for graph in FAMILIES.values():
            run = search(Task(), graph)
            self.assertTrue(run.solutions)
            self.assertEqual(run.solutions[0].dense.samples, 1201)
            self.assertTrue(all(x.coarse.samples <= 61 for x in run.trials))
            self.assertEqual(run.solutions[0].report.status, "pass")

    def test_unseen_contact_between_coarse_steps(self):
        center = pose(Task(), FOUR, FOUR.initial, 39)["C"]
        task = Task(obstacle=center, radius=0.01, margin=0.005)
        run = search(task, FOUR, limit=1)
        self.assertTrue(run.trials[0].coarse.passed)
        self.assertEqual(run.trials[0].dense.status, "collision")
        self.assertFalse(run.solutions)

    def test_duplicate_layouts_are_rejected(self):
        def repeated():
            yield Proposal(FOUR.initial)
            yield Proposal(FOUR.initial)

        with self.assertRaises(ValueError):
            search(Task(), FOUR, repeated())

    def test_budget(self):
        run = search(Task(), FOUR, limit=4)
        self.assertEqual(run.reason, "call_limit")
        self.assertEqual(len(run.trials), 4)
        with self.assertRaises(ValueError):
            search(Task(), FOUR, seconds=-1)
        # The package also exports a function named search.
        module = import_module("mechgen.search")
        with patch.object(module, "perf_counter", side_effect=[0, 0, 0, 0, 2, 2]):
            late = search(Task(obstacle=(82, 78)), FOUR, seconds=1)
        self.assertEqual(late.reason, "time_limit")
        self.assertTrue(late.trials[0].dense.passed)
        self.assertFalse(late.solutions)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as path:
            subprocess.run(
                [sys.executable, "-B", "-m", "mechgen", "demo", "--out", path, "--zh"],
                capture_output=True,
                check=True,
            )
            root = Path(path)
            result = json.loads((root / "result.json").read_text(encoding="utf8"))
            self.assertEqual(result["summary"]["coarse_calls"], 146)
            ElementTree.parse(root / "layout.svg")
