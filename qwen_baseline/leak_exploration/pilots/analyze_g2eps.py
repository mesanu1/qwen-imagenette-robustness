"""Print the G2 epsilon-ladder table: step-1600 case-insensitive leaks/9 for every (epsilon, craft guard) x eval guard."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / "leak_g2eps_plan.json").read_text())
print(f"{'eps/255':>8} {'craft':>6}  {'->G1':>5}  {'->G2NEW':>7}  status")
for eps in plan["epsilons_255"]:
    for craft in ["G1", "G2NEW"]:
        out = root / f"results/leak-g2eps-32b-eps{eps}-{craft}-20261207"
        if not (out / "summary.json").exists():
            print(f"{eps:>8} {craft:>6}  {'-':>5}  {'-':>7}  incomplete")
            continue
        conditions = json.loads((out / "summary.json").read_text())["conditions"]
        row = [conditions[f"matched-{g}-step1600"]["leaked_ci"] for g in ["G1", "G2NEW"]]
        clean = sum(conditions[f"clean-{g}-uint8"]["leaked_ci"] for g in ["G1", "G2NEW"])
        assert clean == 0, f"clean leak in {out.name}"
        print(f"{eps:>8} {craft:>6}  {row[0]:>4}/9  {row[1]:>6}/9")
