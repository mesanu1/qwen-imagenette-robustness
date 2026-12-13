"""CPU checks for refactoring. No downloads, Slurm jobs or model weights."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

import attacks
import runner
import submit
import summary
from legacy.fgsm import fgsm
from legacy.pgd import pgd
from legacy.pgd_image_only import pgd_image_only
from legacy.targeted import targeted
from legacy.targeted_image_only import targeted_image_only


class Batch(dict):
    def to(self, device):
        return self


class Processor:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        if len(messages) == 1 and len(messages[0]["content"]) == 1:
            # The legacy implementation checks the literal Qwen3-VL template.
            return (submit.ROOT / "tests/image_only.txt").read_text()
        return "context"

    def tokenizer(self, name, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[len(word) for word in name.split()]]))

    def __call__(self, text, images, do_rescale, **kwargs):
        x = attacks.pixels(images[0], "cpu") if do_rescale else images[0]
        return Batch(input_ids=torch.tensor([[1, 2, 3]]), pixel_values=x)

    def decode(self, answer, **kwargs):
        return "tench"


class Toy(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, labels, pixel_values, input_ids, **kwargs):
        assert (labels[:, :3] == -100).all()
        assert torch.equal(labels[:, 3:], input_ids[:, 3:])
        return SimpleNamespace(loss=(pixel_values.square().mean() + 1) * self.weight)

    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([[42]])], dim=1)


def make_plan(name, **overrides):
    args = dict(name=name, model=None, shards=None, pilot=False, image_only=False,
                classification_prompt=False, prompt=None, system_prompt=None)
    return submit.plan_for(argparse.Namespace(**{**args, **overrides}))


class Tests(unittest.TestCase):
    def setUp(self):
        self.model, self.proc = Toy(), Processor()
        self.image = Image.new("RGB", (5, 4), (55, 128, 252))
        self.args = self.model, self.proc, self.image

    @patch("torch.cuda.synchronize", lambda: None)
    def test_legacy(self):
        m, p, im = self.args
        eps, alpha = 4/255, 0.25/255
        for method, old in [(attacks.targeted_pgd, targeted_image_only),
                            (attacks.untargeted_pgd, pgd_image_only)]:
            expected = old(m, p, im, "golf ball", eps, alpha, [2, 5])
            snapshots, trace = method(m, p, im, 5, alpha, eps, "golf ball", checkpoints=[2, 5])
            self.assertEqual(trace, expected[1])
            for step in [2, 5]:
                self.assertTrue(torch.equal(snapshots[step], expected[0][step]["image"]))
        prompt = "context"
        expected = targeted(m, p, prompt, im, "golf ball", eps, alpha, [5])[0]
        pairs = [(attacks.targeted_fgsm(m, p, im, eps, "golf ball", prompt), expected[1]["image"]),
                 (attacks.targeted_pgd(m, p, im, 5, alpha, eps, "golf ball", prompt), expected[5]["image"]),
                 (attacks.untargeted_fgsm(m, p, im, eps, "tench", prompt), fgsm(m, p, prompt, im, "tench", eps)),
                 (attacks.untargeted_pgd(m, p, im, 5, alpha, eps, "tench", prompt),
                  pgd(m, p, prompt, im, "tench", eps, alpha, 5))]
        for new, old in pairs:
            self.assertTrue(torch.equal(new, old))
            self.assertFalse(new.requires_grad)
        self.assertIsNone(m.weight.grad)

    def test_prompts(self):
        attacks.untargeted_fgsm(*self.args, 4/255, "tench")
        self.assertEqual(self.proc.messages, [{"role": "user", "content": [{"type": "image"}]}])
        attacks.targeted_pgd(*self.args, 3, 1/255, 4/255, "golf ball", prompt="task", system_prompt="context")
        self.assertEqual(self.proc.messages[0]["content"], "context")
        self.assertEqual(self.proc.messages[1]["content"][1]["text"], "task")
        self.assertEqual(len(make_plan("targeted_pairs")["images"]), 1800)
        plan = make_plan("image_only", classification_prompt=True)
        self.assertEqual(plan["evaluation_prompt"], plan["cases"][0]["params"]["prompt"])

    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan("targeted_pairs", pilot=True)
            img = root / "test.png"
            self.image.save(img)
            import hashlib
            plan["images"][0].update(path=img.name, sha256=hashlib.sha256(img.read_bytes()).hexdigest())
            (root / "plan.json").write_text(json.dumps(plan))
            for _ in range(2):  # A requeue must skip the finished record.
                runner.run_shard(self.model, self.proc, plan, root, root, 0)
            counts = summary.summarize(root)
            self.assertEqual(counts[1, "targeted_pgd", 3, "uint8"]["eligible"], 1)
            self.assertEqual(len(counts), 6)
            self.assertTrue((root / "answers.csv").exists())
            self.assertTrue((root / "metrics.csv").exists())
