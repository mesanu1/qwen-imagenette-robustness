"""CPU-only checks for the Auto-PGD schedule, pixel constraints and recipe."""
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

import attacks
from test_pipeline import Processor, Toy, make_plan


class AutoPGDTests(unittest.TestCase):
    def setUp(self):
        self.model, self.proc = Toy(), Processor()
        self.image = Image.new("RGB", (5, 4), (1, 128, 254))
        self.args = self.model, self.proc, self.image

    def test_direction_and_budget(self):
        eps = 4/255
        x = attacks.pixels(self.image, "cpu")
        for method, sign in [(attacks.untargeted_apgd, 1), (attacks.targeted_apgd, -1)]:
            updates = []
            saved, trace = method(*self.args, 20, eps, "gas pump", checkpoints=[1, 4, 20],
                                  progress=updates.append)
            # This model's loss increases monotonically with every pixel.
            for y in saved.values():
                torch.testing.assert_close(y, (x + sign * eps).clamp(0, 1))
                self.assertFalse(y.requires_grad)
            self.assertEqual(updates, [0, 10, 20])
            self.assertEqual(trace[4]["step_size"], 2 * eps)
            self.assertEqual(trace[5]["step_size"], eps)
            self.assertEqual(trace[8]["step_size"], eps / 2)
            self.assertEqual(self.proc.messages, [{"role": "user", "content": [{"type": "image"}]}])
            self.assertIsNone(self.model.weight.grad)
            self.assertTrue(torch.equal(x, method(*self.args, 2, 0, "tench")))

    def test_momentum_and_rollback(self):
        image = Image.new("RGB", (2, 2), (128, 128, 128))
        start = 128/255
        seen = []

        class Bowl(Toy):
            def forward(self, pixel_values, **kwargs):
                seen.append(pixel_values[0, 0, 0].item())
                return SimpleNamespace(loss=(pixel_values - 0.53).square().mean())

        saved, trace = attacks.targeted_apgd(Bowl(), self.proc, image, 10, 0.08, "church",
                                             checkpoints=[2, 3])
        # The first two steps overshoot. Step 3 restarts at the best point (step 0)
        # with half the step size, then mixes 75% of +0.08 with 25% of -0.08.
        for value, delta in zip(seen, [0, 0.08, -0.02, 0.04]):
            self.assertAlmostEqual(value, start + delta, places=6)
        self.assertEqual(trace[2]["best_step"], 0)
        self.assertEqual(trace[3]["best_step"], 3)
        self.assertAlmostEqual(saved[3].mean().item(), start + 0.04, places=6)

    def test_seed_and_checkpoints(self):
        params = dict(steps=25, epsilon=4/255, target="gas pump", seed=42,
                      prompt="Describe this.", system_prompt="Example")
        saved, trace = attacks.targeted_apgd(*self.args, checkpoints=[1, 5, 25], **params)
        last, other = attacks.targeted_apgd(*self.args, checkpoints=[25], **params)
        self.assertEqual(trace, other)
        self.assertTrue(torch.equal(saved[25], last[25]))
        self.assertTrue(torch.equal(last[25], attacks.targeted_apgd(*self.args, **params)))
        self.assertEqual(self.proc.messages[0]["content"], "Example")
        self.assertEqual(self.proc.messages[1]["content"][1]["text"], "Describe this.")
        for y in saved.values():
            self.assertLessEqual((y - attacks.pixels(self.image, "cpu")).abs().max(), 4/255 + 1e-6)
            self.assertTrue(0 <= y.min() and y.max() <= 1)

    def test_recipe_matches_pgd(self):
        pgd, apgd = make_plan("small_1600"), make_plan("small_apgd")
        self.assertEqual(apgd["images"], pgd["images"])
        self.assertEqual(apgd["evaluation_prompt"], pgd["evaluation_prompt"])
        for case in pgd["cases"]:
            case["method"] = case["method"].replace("_pgd", "_apgd")
            del case["params"]["step_size"]
        self.assertEqual(apgd["cases"], pgd["cases"])
