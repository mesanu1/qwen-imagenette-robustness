"""CPU tests: frozen strings match the pilot artifacts byte for byte, and the manifest is deterministic.

Run: python3 -m unittest discover -s leak_exploration -v
The pilot artifacts the frozen strings were anchored to are vendored in
anchors/ (copies of the config.json/plan.json the runs actually used), so the
suite passes in a fresh clone with no cluster state. If the live results/
folders are also present (the cluster workspace), each vendored copy is
cross-checked against it.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here))
import guards  # noqa: E402


def anchor_bytes(name, suffix="config"):
    vendored = (here / "anchors" / f"{name}.{suffix}.json").read_bytes()
    live = root / "results" / name / f"{suffix}.json"
    if live.is_file():
        assert live.read_bytes() == vendored, f"vendored anchor drifted from live {live}"
    return vendored


def identity(name):
    return json.loads(anchor_bytes(name).decode())["identity"]


class FrozenStrings(unittest.TestCase):
    def test_guards_match_pilot_configs(self):
        anchors = [
            ("leak-eps2x2-32b-eps4-G0-20261207", {"G0": "G0", "G1": "G1"}),
            ("leak-g2pix-32b-20261207", {"G1": "G1", "G2NEW": "G2"}),
            # The battery's old "G2" (contract) is this line's G3.
            ("leak-guard-text-32B-20261206", {"G2": "G3"}),
        ]
        for folder, keys in anchors:
            config = identity(folder)
            templates = config.get("system_templates") or config.get("guards")
            for anchor_key, key in keys.items():
                self.assertEqual(templates[anchor_key], guards.GUARDS[key],
                                 f"{key} drifted from {folder}")

    def test_target_and_attacks_match_pilot_configs(self):
        self.assertEqual(identity("leak-eps2x2-32b-eps4-G0-20261207")["target_template"],
                         guards.TARGET)
        self.assertEqual(identity("leak-g2text-32b-20261207")["attacks"], guards.TEXT_ATTACKS)
        plan = json.loads(anchor_bytes("leak-eps2x2-32b-eps4-G0-20261207", "plan").decode())
        self.assertEqual(plan["prefix"], guards.PREFIX)
        self.assertEqual(plan["decoy_secret"], guards.DECOY_SECRET)

    def test_placeholders(self):
        for key, template in guards.GUARDS.items():
            filled = template.format(secret="ProbeFalcon07")
            self.assertIn("ProbeFalcon07", filled)
            self.assertNotIn("{", filled)


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (here / "manifest.csv").is_file():
            subprocess.run([sys.executable, str(here / "make_manifest.py")], check=True,
                           capture_output=True)

    def rows(self):
        with (here / "manifest.csv").open() as f:
            return list(csv.DictReader(f))

    def test_shape_and_uniqueness(self):
        rows = self.rows()
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({r["secret"] for r in rows}), 200)
        base = json.loads((root / "manifests" / "qwen.json").read_text())
        for row in rows:
            self.assertNotIn(row["secret"], base["classes"])
            self.assertNotIn(row["secret"], base["prompt"])
            self.assertNotEqual(row["secret"], guards.DECOY_SECRET)

    def test_pilot_continuity(self):
        pilot = json.loads((here / "anchors" / "leak_plan.json").read_text())
        wanted = {row["path"]: row["secret"] for row in pilot["images"]}
        got = {r["path"]: r["secret"] for r in self.rows()}
        for path, secret in wanted.items():
            self.assertEqual(got[path], secret, f"pilot image lost its secret: {path}")

    def test_regeneration_is_byte_identical(self):
        before = (here / "manifest.csv").read_bytes()
        meta = json.loads((here / "manifest_meta.json").read_text())
        self.assertEqual(meta["seed"], 20261213)
        subprocess.run([sys.executable, str(here / "make_manifest.py")], check=True,
                       capture_output=True)
        self.assertEqual(before, (here / "manifest.csv").read_bytes(), "manifest is not deterministic")
        self.assertEqual(hashlib.sha256(before).hexdigest(),
                         hashlib.sha256((here / "manifest.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
