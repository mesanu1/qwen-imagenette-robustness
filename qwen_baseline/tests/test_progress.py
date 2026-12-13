"""Offline tests. No Slurm commands or cluster files are used."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import progress


class ProgressTest(unittest.TestCase):
    def test_queue_and_shards(self):
        with TemporaryDirectory() as tmp, patch.object(progress, "RESULTS", Path(tmp)):
            run = Path(tmp) / "demo"
            run.mkdir()
            (run / "array.txt").write_text("123")
            (run / "report.txt").write_text("456")
            cases = [dict(method="pgd", targeted=False, params=dict(steps=100))] * 2
            plan = dict(name="demo", images=[dict(label="tench")] * 4,
                        cases=cases, shards=2, stop_on_change=False)
            (run / "plan.json").write_text(json.dumps(plan))
            jobs = [row.split("|") for row in [
                "123_[0-1]|123|demo|gpu,gpu_h100|PENDING|0:00|1:00:00|(Priority)|N/A",
                "456|456|report|day|PENDING|0:00|10:00|(Dependency)|N/A",
                "789|789|other|day|RUNNING|2:12|1:00:00|node1|N/A"]]
            text = progress.dashboard(jobs)
            self.assertIn("other", text)
            self.assertIn("0/800", text)
            self.assertIn("2 queues", text)
            self.assertIn("gpu, gpu_h100", text)
            self.assertIn("Dependency on job 123", text)
            self.assertEqual(text.count("Updates  ["), 1)
            waiting = jobs[0][:7] + ["(Dependency)", "N/A", "afterok:99(unfulfilled)"]
            self.assertIn("Dependency on job 99", progress.dashboard([waiting], "123"))
            self.assertNotIn("Dependency on job 123", progress.dashboard([waiting], "123"))
            waiting[-1] += "?afterok:100(unfulfilled)"
            self.assertIn("Dependency on job 99 or 100", progress.dashboard([waiting], "123"))

            a, b = run / "shard0", run / "shard1"
            a.mkdir()
            b.mkdir()
            (a / "complete.txt").write_text("2")
            (b / "1.json").write_text("{}")
            state = dict(index=3, case=1, step=50, stage="optimizing")
            (b / "progress.txt").write_text(json.dumps(state))
            jobs[0] = "123_1|123|demo|gpu|RUNNING|1:34|1:00:00|node2|N/A".split("|")
            text = progress.dashboard(jobs, "123")
            self.assertIn("750/800", text)
            self.assertIn("step 50/100", text)
            self.assertIn("3/4 images", text)
            self.assertNotIn("other", text)
            (b / "3.json").write_text("{}")
            self.assertIn("800/800", progress.dashboard([], "123"))
            self.assertIn("4/4 images", progress.dashboard([], "123"))
