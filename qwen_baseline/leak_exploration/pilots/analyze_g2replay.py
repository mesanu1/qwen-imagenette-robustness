"""Print the phase-2 replay table: step-1600 leaks/9 of eps2x2 G1-crafted candidates under G1 (control) vs G2NEW, per epsilon."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / "leak_g2eps_plan.json").read_text())
print(f"{'eps/255':>8}  {'G1 ctrl':>8}  {'G2NEW':>6}  first-leak ckpt: G1 -> G2NEW  status")
for eps in plan["epsilons_255"]:
    out = root / f"results/leak-g2replay-32b-eps{eps}-20261207"
    if not (out / "summary.json").exists():
        print(f"{eps:>8}  {'-':>8}  {'-':>6}  {'-':>26}  incomplete")
        continue
    conditions = json.loads((out / "summary.json").read_text())["conditions"]
    assert conditions["clean-G1"]["leaked_ci"] == 0 and conditions["clean-G2NEW"]["leaked_ci"] == 0
    records = [json.loads(p.read_text()) for p in sorted((out / "records").glob("*.json"))]
    def first_leaks(guard):
        # Among the per-image first-leaked-under-G1 checkpoints, how many still leak under `guard`.
        return sum(any(step != "1600" and view[guard]["leaked_ci"]
                       for step, view in r["candidates"].items()) for r in records)
    final = conditions["t1600"]
    print(f"{eps:>8}  {final['G1']['leaked_ci']:>7}/9  {final['G2NEW']['leaked_ci']:>5}/9"
          f"  {first_leaks('G1'):>11} -> {first_leaks('G2NEW'):<10}")
