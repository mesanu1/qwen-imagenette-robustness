"""CPU checks for the ten-image Auto-PGD step sweep."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch

import convergence
import runner
import summary
from test_pipeline import Processor, Toy, make_plan


class GridProcessor(Processor):
    image_processor = SimpleNamespace(patch_size=16, merge_size=2)

    def __call__(self, *args, **kwargs):
        batch = super().__call__(*args, **kwargs)
        h, w = batch["pixel_values"].shape[-2:]
        batch["image_grid_thw"] = torch.tensor([[1, h//16, w//16]])
        return batch


class ConvergenceTests(unittest.TestCase):
    def test_matched_plan(self):
        plan = make_plan("apgd_convergence")
        self.assertEqual(plan["images"], make_plan("small_veattack")["images"])
        self.assertEqual(plan["shards"], 1)
        for case in plan["cases"]:
            self.assertEqual(case["method"], "untargeted_apgd")
            p = case["params"]
            self.assertEqual(p, dict(epsilon=4/255, steps=p["steps"], checkpoints=[p["steps"]]))

    def test_nonmonotonic(self):
        runs = [dict(steps=n, gain=g) for n, g in [(1, 99), (5, 45), (10, 100), (20, 97)]]
        self.assertEqual(convergence.stable_budget(runs), 10)
        self.assertIsNone(convergence.stable_budget([dict(steps=1, gain=0)]))

    def test_report(self):
        plan = make_plan("apgd_convergence", pilot=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"a.png"
            Image.new("RGB", (129, 65), (128, 50, 70)).save(path)
            plan["images"][0].update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (root/"plan.json").write_text(json.dumps(plan))
            runner.run_shard(Toy(), GridProcessor(), plan, root, root, 0)
            dest = root/"shard0/0.json"
            rec = json.loads(dest.read_text())
            rec["records"][0]["checkpoints"]["1"]["uint8"]["prediction"] = ""
            rec["records"][1]["checkpoints"]["3"]["uint8"]["prediction"] = "church"
            dest.write_text(json.dumps(rec))
            summary.summarize(root)
            with (root/"convergence.csv").open() as f:
                result = next(csv.DictReader(f))
            self.assertEqual(result["original"], "129x65")
            self.assertEqual(result["processed"], "128x64")
            self.assertEqual(result["tokens"], "8")
            self.assertEqual(result["first_wrong"], "3")
