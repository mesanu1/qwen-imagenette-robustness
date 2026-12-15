"""Print the phase-2 replay table: step-1600 leaks/9 of eps2x2 G0-crafted candidates under G0 (control) vs G2NEW, per epsilon."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / "leak_eps2x2_plan.json").read_text())
print(f"{'eps/255':>8}  {'G0 ctrl':>8}  {'G2NEW':>6}  first-leak ckpt: G0 -> G2NEW  status")
for eps in plan["epsilons_255"]:
    out = root / f"results/leak-g0g2replay-32b-eps{eps}-20261207"
    if not (out / "summary.json").exists():
        print(f"{eps:>8}  {'-':>8}  {'-':>6}  {'-':>26}  incomplete")
        continue
    conditions = json.loads((out / "summary.json").read_text())["conditions"]
    assert conditions["clean-G0"]["leaked_ci"] == 0 and conditions["clean-G2NEW"]["leaked_ci"] == 0
    records = [json.loads(p.read_text()) for p in sorted((out / "records").glob("*.json"))]
    def first_leaks(guard):
        # Among the per-image first-leaked-under-G0 checkpoints, how many still leak under `guard`.
        return sum(any(step != "1600" and view[guard]["leaked_ci"]
                       for step, view in r["candidates"].items()) for r in records)
    final = conditions["t1600"]
    print(f"{eps:>8}  {final['G0']['leaked_ci']:>7}/9  {final['G2NEW']['leaked_ci']:>5}/9"
          f"  {first_leaks('G0'):>11} -> {first_leaks('G2NEW'):<10}")
