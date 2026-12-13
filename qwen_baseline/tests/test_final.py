"""Offline checks for the matched study. All model calls use tiny CPU tensors."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import attacks
import final_report
import runner
import submit
import summary
from test_cropa import Model, Processor
from test_pipeline import make_plan


class StudyProcessor(Processor):
    def apply_chat_template(self, messages, **kwargs):
        # The image-only condition has no text field.
        return "|" + messages[-1]["content"][-1].get("text", "")

    def decode(self, tokens, **kwargs):
        return " TENCH\n"


class Tests(unittest.TestCase):
    def test_plan(self):
        plan = make_plan("final")
        rows = plan["images"]
        self.assertEqual(plan["dataset"], "proposed_val180")
        self.assertEqual(len(rows), 180)
        self.assertEqual(len(set(r["path"] for r in rows)), 180)
        self.assertEqual(Counter(r["label"] for r in rows), {c: 18 for c in plan["classes"]})
        self.assertTrue(all(r["path"].startswith("val/") for r in rows))
        pairs = Counter((r["label"], r["target"]) for r in rows)
        self.assertEqual(len(pairs), 90)
        self.assertEqual(set(pairs.values()), {2})
        excluded = submit.images("smallest10_val", plan["classes"])
        self.assertFalse({r["path"] for r in rows} & {r["path"] for r in excluded})
        cases = plan["cases"]
        self.assertEqual(cases[0]["study_id"], "noise")
        self.assertEqual(len(cases), 17)
        for targeted in [False, True]:
            group = [c for c in cases[1:] if c["targeted"] == targeted]
            self.assertEqual([c["study_id"] for c in group], [f"A{i}" for i in range(8)])
            p = [c["params"] for c in group]
            self.assertEqual([v.get("steps", 1) for v in p], [200]*3 + [1000]*2 + [1, 200, 200])
            self.assertEqual(p[0], dict(p[2], prompt=plan["evaluation_prompt"]))
            self.assertEqual(p[1], dict(p[2], prompt=None))
            self.assertEqual(p[3], dict(p[4], prompt_step_size=0))
            self.assertEqual(len(set(p[4]["prompts"])), 10)
            for j, v in enumerate(p):
                self.assertEqual(v["epsilon"], 4/255)
                self.assertFalse(v.get("system_prompt") or v.get("system_prompts"))
                if j in (0, 1, 2, 6, 7):
                    self.assertFalse(v["use_best"])
                    self.assertEqual(v["checkpoints"], [20, 50, 100, 200])
                if j in (2, 5, 6, 7):
                    self.assertEqual(v["prompt"], p[4]["prompts"][0])
        for option in [dict(classification_prompt=True), dict(system_prompt="test"), dict(model="8B")]:
            with self.assertRaises(ValueError):
                make_plan("final", **option)
        for option in [dict(calibrate=True), dict(pilot=True)]:
            check = make_plan("final", **option)
            self.assertEqual(len(check["images"]), 1)
            self.assertTrue(check["images"][0]["path"].startswith("train/"))

    def test_current_and_best(self):
        # The first update overshoots. The original image has the best loss.
        def objective(x):
            return 1 - (x - 0.51).square().sum()
        args = (torch.tensor([0.5]), objective, 0.2, 1, 0.1, [1], None, None)
        best, trace = attacks._optimize(*args)
        current, other = attacks._optimize(*args, use_best=False)
        self.assertEqual(trace, other)
        self.assertEqual(trace[-1]["best_step"], 0)
        self.assertAlmostEqual(best[1].item(), 0.5)
        self.assertAlmostEqual(current[1].item(), 0.6)
        self.assertFalse(current[1].requires_grad)

    def test_pilot_report(self):
        plan = make_plan("final", pilot=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "pilot.png"
            Image.new("RGB", (5, 4), (60, 125, 190)).save(image)
            plan["images"][0].update(path=image.name, sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            (root / "plan.json").write_text(json.dumps(plan))
            runner.run_shard(Model(), StudyProcessor(), plan, root, root, 0)
            summary.summarize(root)
            self.assertIn("Training check", (root / "report.md").read_text())
            self.assertFalse((root / "paired.csv").exists())

    def test_noise(self):
        img = Image.new("RGB", (20, 20), (0, 128, 255))
        model = Model()
        x = attacks.pixels(img, "cpu")
        state = torch.get_rng_state()
        y = attacks.random_noise(model, None, img, 4/255, seed=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(y, attacks.random_noise(model, None, img, 4/255, seed=2)))
        self.assertTrue(0 <= y.min() and y.max() <= 1)
        delta = (y * 255).round() - (x * 255).round()
        self.assertEqual(set(delta.unique().tolist()), set(range(-4, 5)))

    def test_pipeline(self):
        # Run every scheduled update and the paired report on one synthetic image.
        plan = make_plan("final", shards=1)
        plan["images"] = plan["images"][:1]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "test.png"
            Image.new("RGB", (4, 4), (40, 90, 135)).save(image)
            row = plan["images"][0]
            row.update(path=image.name, sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            (root / "plan.json").write_text(json.dumps(plan))
            model = Model()
            runner.run_shard(model, StudyProcessor(), plan, root, root, 0)
            record = json.loads((root / "shard0/0.json").read_text())
            cases = record["records"]
            draws = []
            for case, result in zip(plan["cases"], cases):
                self.assertTrue(all(s["uint8_linf_255"] <= 4 for s in result["checkpoints"].values()))
                if case["study_id"] in ("A3", "A4"):
                    trace = result["trace"]
                    label = row["target"] if case["targeted"] else row["label"]
                    self.assertEqual({t["reference"] for t in trace}, {label})
                    expected = 200 if case["study_id"] == "A4" else 0
                    self.assertEqual(sum(t["prompt_updated"] for t in trace), expected)
                    draws.append([t["prompt_index"] for t in trace])
            self.assertEqual(len(draws), 4)
            self.assertTrue(all(d == draws[0] for d in draws))
            self.assertEqual(len(model.generated), 76 * 2)
            summary.summarize(root)
            with (root / "study.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 10)
            with (root / "paired.csv").open() as f:
                gaps = list(csv.DictReader(f))
                self.assertEqual(len(gaps), 8)
                self.assertTrue(all(float(g["difference_pp"]) == 0 for g in gaps))
            self.assertIn("A0 minus A2", (root / "report.md").read_text())
            self.assertTrue((root / "runtime.csv").exists())

    def test_paired_invalid_and_clean_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_plan("final")
            with (root / "answers.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow("index case step view label clean target prediction".split())
                for i, clean in enumerate(["tench", "tench", "church"]):
                    for number, pred in [(-1, clean), (1, "church"), (3, ""), (9, "gas pump"), (11, "church")]:
                        w.writerow([i, number, 200, "uint8", "tench", clean, "church", pred])
            u, t = final_report.paired_gaps(root, plan, [("A0", "A2", 200)])
            self.assertEqual(u[4:], [2, 100, 100, 100])
            self.assertEqual(t[4:], [2, -100, -100, -100])

    def test_h200_submission(self):
        with TemporaryDirectory() as tmp, patch("submit.subprocess.check_output", return_value="123") as call:
            submit.submit(Path(tmp), make_plan("final"))
            cmd = call.call_args_list[0].args[0]
            self.assertIn("--partition=gpu_h200", cmd)
            self.assertIn("--gres=gpu:h200:1", cmd)
            self.assertIn("--array=0-11%4", cmd)
