"""Analytic CPU checks for the C&W objectives. No model downloads or job submissions."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch

import attacks
import runner
import summary
from test_pipeline import Processor, Toy, make_plan


class TwoClasses(Toy):
    def forward(self, labels, input_ids, pixel_values, **kwargs):
        assert (labels[0, :3] == -100).all()
        assert torch.equal(labels[:, 3:], input_ids[:, 3:])
        ids = labels[0, 3:].tolist()
        # The true and rival log-probabilities cross when the first red pixel passes 0.5.
        red = pixel_values[0, 0, 0]
        if ids == [5]:  # tench
            nll = 1 + red
        elif ids in ([3, 4], [6]):  # gas pump, church
            nll = 2 - red
        else:
            nll = 4 + red
        # Match Qwen's mean token loss. The attack should sum over the answer.
        return SimpleNamespace(loss=self.weight * nll / len(ids))


class CWTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (4, 3), (102, 0, 255))
        self.x = attacks.pixels(self.image, "cpu")
        self.model, self.proc = TwoClasses(), Processor()
        self.args = self.model, self.proc, self.image
        self.classes = ["tench", "gas pump", "dog"]

    def test_loss(self):
        scores = torch.tensor([-8., -2., -5.], requires_grad=True)
        self.assertEqual(attacks.cw_loss(scores, 1).item(), 3)
        self.assertEqual(attacks.cw_loss(scores, 1, targeted=True, kappa=2).item(), -2)
        self.assertEqual(attacks.cw_loss(scores, 2, kappa=4).item(), -3)
        attacks.cw_loss(scores, 0, targeted=True).backward()
        torch.testing.assert_close(scores.grad, torch.tensor([-1., 1., 0.]))
        with self.assertRaises(ValueError):
            attacks.cw_loss(scores, 1, kappa=-1)

    def test_pgd(self):
        for method in [attacks.targeted_pgd_cw, attacks.untargeted_pgd_cw,
                       attacks.targeted_apgd_cw, attacks.untargeted_apgd_cw]:
            kw = dict(steps=8, epsilon=0.2, classes=self.classes, checkpoints=[1, 8], kappa=0.05)
            if "_pgd_" in method.__name__:
                kw["step_size"] = 0.05
            if method.__name__.startswith("targeted"):
                kw["target"] = "gas pump"
            else:
                kw["label"] = "tench"
            saved, trace = method(*self.args, **kw)
            self.assertEqual(trace[0]["surrogate_prediction"], "tench")
            self.assertAlmostEqual(trace[0]["loss"], 0.2, places=5)
            self.assertTrue(trace[-1]["surrogate_success"])
            self.assertGreaterEqual(saved[8][0, 0, 0].item(), 0.525)
            for y in saved.values():
                self.assertTrue(0 <= y.min() and y.max() <= 1)
                self.assertLessEqual((y - self.x).abs().max().item(), 0.200001)
                self.assertFalse(y.requires_grad)
            self.assertEqual(self.proc.messages, [{"role": "user", "content": [{"type": "image"}]}])
        self.assertIsNone(self.model.weight.grad)

    def test_raw_margin_keeps_updating(self):
        for method, name in [(attacks.targeted_pgd_margin, "gas pump"),
                             (attacks.untargeted_pgd_margin, "tench")]:
            saved, trace = method(*self.args, 8, 0.04, 0.25, name, classes=self.classes,
                                  checkpoints=[3, 8])
            self.assertTrue(trace[3]["surrogate_success"])
            self.assertEqual([t["step"] for t in trace], list(range(9)))
            self.assertGreater(trace[8]["margin"], trace[3]["margin"])
            self.assertAlmostEqual(saved[3][0, 0, 0].item(), 0.52, places=5)
            self.assertAlmostEqual(saved[8][0, 0, 0].item(), 0.65, places=5)
            self.assertTrue(all(t["loss"] == -t["margin"] for t in trace))
            self.assertEqual(self.proc.messages, [{"role": "user", "content": [{"type": "image"}]}])

        # The old kappa=0 recipe must still stop at its first positive margin.
        _, trace = attacks.targeted_pgd_cw(*self.args, 8, 0.04, 0.25, "gas pump",
                                           classes=self.classes, checkpoints=[8])
        self.assertEqual(trace[-1]["step"], 3)

    def test_raw_margin_keeps_best_after_crossing(self):
        # A later positive margin can be smaller than an earlier one.
        def objective(x):
            margin = 1 - (x[0] - 0.6).abs()
            return -margin, dict(surrogate_success=True)

        saved, trace = attacks._optimize(torch.tensor([0.4]), objective, 0.5, 2, 0.15,
                                         [1, 2], None, None, minimize=True, cw=True)
        self.assertEqual(trace[2]["best_step"], 1)
        torch.testing.assert_close(saved[1], saved[2])

    def test_l2_search(self):
        for method, name in [(attacks.untargeted_cw_l2, "tench"), (attacks.targeted_cw_l2, "gas pump")]:
            updates = []
            saved, trace = method(*self.args, 40, name, classes=self.classes, lr=0.05,
                                  binary_search_steps=3, initial_c=0.02, checkpoints=[40, 80, 120],
                                  progress=updates.append)
            self.assertEqual(len(trace), 121)
            self.assertEqual(updates[-1], 120)
            self.assertAlmostEqual(trace[41]["c"], 0.2)
            self.assertAlmostEqual(trace[81]["c"], 0.11)
            self.assertTrue(torch.equal(saved[40], self.x))  # No hit in round one.
            for t in [80, 120]:
                best = min(r["l2"] for r in trace[:t+1] if r["surrogate_success"])
                self.assertAlmostEqual((saved[t] - self.x).norm().item(), best, places=6)
                self.assertGreater(saved[t][0, 0, 0].item(), 0.5)
                self.assertTrue(0 <= saved[t].min() and saved[t].max() <= 1)
                self.assertFalse(saved[t].requires_grad)
        self.assertIsNone(self.model.weight.grad)

    def test_already_satisfied_and_no_solution(self):
        saved, trace = attacks.targeted_cw_l2(*self.args, 3, "tench", classes=self.classes,
                                              binary_search_steps=2, checkpoints=[3, 6])
        self.assertEqual(trace[0]["best_l2"], 0)
        self.assertTrue(torch.equal(saved[6], self.x))
        saved, trace = attacks.targeted_cw_l2(*self.args, 3, "gas pump", classes=self.classes,
                                              binary_search_steps=2, checkpoints=[6], kappa=10,
                                              prompt="question", system_prompt="context")
        self.assertIsNone(trace[-1]["best_l2"])
        self.assertTrue(torch.equal(saved[6], self.x))
        self.assertEqual(self.proc.messages[0]["content"], "context")
        self.assertEqual(self.proc.messages[1]["content"][1]["text"], "question")
        with self.assertRaises(ValueError):
            attacks.untargeted_cw_l2(*self.args, 1, "cat", classes=self.classes)

    def test_report(self):
        full = make_plan("small_cw")
        self.assertEqual(full["cases"][0]["params"]["checkpoints"][-1], 100)
        plan = make_plan("small_cw", pilot=True)
        self.assertEqual(plan["cases"][0]["params"]["binary_search_steps"], 1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "source.png"
            self.image.save(path)
            plan["images"][0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (root / "plan.json").write_text(json.dumps(plan))
            runner.run_shard(self.model, self.proc, plan, root, root, 0)
            counts = summary.summarize(root)
            self.assertEqual(counts[1, "targeted_cw_l2", 3, "uint8"]["assigned"], 1)
            with (root / "answers.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[2]["initial_top_class"], "tench")
            self.assertEqual(rows[2]["margin_met"], "False")
            self.assertEqual(float(rows[2]["l2"]), 0)
            self.assertIn("L2 objective", (root/"report.md").read_text())
            # A large L2 candidate must not be silently clipped to the PGD epsilon.
            scored = runner.score(self.model, self.proc, plan, "test", plan["images"][0],
                                  "church", self.x, 1 - self.x, None, None)
            self.assertEqual(scored["uint8_linf_255"], 255)
            self.assertAlmostEqual(scored["float_l2"], scored["uint8_l2"], places=5)
