"""Offline tests for untargeted vision-only PGD."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from PIL import Image

import attacks
import runner
import summary
from test_pipeline import Batch, Processor, Toy, make_plan


class Visual(torch.nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.merger = torch.nn.Identity()
        self.inputs = []

    def forward(self, x, grid_thw):
        self.inputs.append(x.detach())
        # Each pixel is one mock patch. Only the pre-merger tokens are usable.
        self.merger(x.movedim(0, -1).reshape(-1, 3))
        return None


def image_processor(images, do_rescale, **kwargs):
    assert not do_rescale
    return Batch(pixel_values=images[0], image_grid_thw=torch.tensor([[1, 4, 5]]))


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (5, 4), (10, 127, 254))
        self.model = Toy()
        self.model.model = torch.nn.Module()
        self.model.model.visual = Visual()
        self.proc = SimpleNamespace(image_processor=image_processor)

    def test_vision_only_pgd(self):
        # This processor has no tokenizer or chat template.
        eps, alpha = 4/255, 1/255
        args = self.model, self.proc, self.image, 12, alpha, eps
        saved, trace = attacks.untargeted_veattack(*args, checkpoints=[1, 5, 12], seed=7)
        vision = self.model.model.visual
        self.assertEqual(len(vision.inputs), 14)  # clean, random start, 12 PGD updates
        clean, start, first = vision.inputs[:3]
        self.assertFalse(torch.equal(clean, start))
        x = start.clone().requires_grad_(True)
        loss = 1 - torch.cosine_similarity(x, clean, dim=0).mean()
        grad = torch.autograd.grad(loss, x)[0]
        expected = clean + (x + alpha * grad.sign() - clean).clamp(-eps, eps)
        torch.testing.assert_close(first, expected.clamp(0, 1))
        self.assertAlmostEqual(trace[0]["loss"], loss.item(), places=6)
        self.assertGreater(trace[-1]["best_loss"], trace[0]["loss"])
        for step, y in saved.items():
            self.assertFalse(y.requires_grad)
            self.assertLessEqual((y - clean).abs().max(), eps + 1e-6)
            self.assertTrue(0 <= y.min() and y.max() <= 1)
            self.assertTrue(torch.equal(y, vision.inputs[trace[step]["best_step"] + 1]))
        self.assertTrue(torch.equal(saved[12], attacks.untargeted_veattack(*args, seed=7)))
        self.assertFalse(vision.merger._forward_pre_hooks)
        self.assertIsNone(self.model.weight.grad)

    def test_zero_budget_and_prompt_guard(self):
        x = attacks.untargeted_veattack(self.model, self.proc, self.image, 2, 1/255, 0)
        self.assertTrue(torch.equal(x, attacks.pixels(self.image, "cpu")))
        with self.assertRaisesRegex(ValueError, "vision encoder"):
            make_plan("small_veattack", classification_prompt=True)

    def test_report(self):
        plan = make_plan("small_veattack", pilot=True)
        self.assertEqual(plan["images"], make_plan("small_1600", pilot=True)["images"])
        proc = Processor()
        proc.image_processor = image_processor
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "source.png"
            self.image.save(path)
            plan["images"][0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (root / "plan.json").write_text(json.dumps(plan))
            runner.run_shard(self.model, proc, plan, root, root, 0)
            counts = summary.summarize(root)
            self.assertEqual(counts[0, "untargeted_veattack", 3, "uint8"]["eligible"], 1)
            self.assertEqual((root / "shard0/attack_context_0.txt").read_text(), "")
            self.assertTrue((root / "shard0/evaluation_context.txt").read_text())
            self.assertIn("vision encoder only", (root / "report.md").read_text())
