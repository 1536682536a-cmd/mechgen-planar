import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Install the learn extra for CPU training"
)
class LearningTests(unittest.TestCase):
    def test_fit_save_load_and_route(self):
        import torch

        from mechgen import FAMILIES, Task, search
        from mechgen.learning import fit, learned, load

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            info = fit(path, samples=72, epochs=32)
            self.assertGreater(info["gate_positive"], 0)
            model, metadata = load(path)
            self.assertEqual(info, metadata)
            self.assertLessEqual(info["low"], info["high"])
            for g in FAMILIES.values():
                task = Task()
                for policy in ("generate", "always", "adaptive"):
                    stream = learned(task, g, model, info, mode=policy)
                    run = search(task, g, stream, limit=18, max_solutions=None)
                    self.assertEqual(len(run.trials), 18)
                    for trial in run.trials:
                        self.assertEqual(len(trial.proposal.lengths), len(g.links))
                        if trial.proposal.source == "repair":
                            self.assertNotEqual(policy, "generate")
                            self.assertIsNotNone(trial.proposal.parent)
                            self.assertIn(trial.proposal.allocation, (2, 5))
                    self.assertTrue(all(t.dense.passed for t in run.solutions))
