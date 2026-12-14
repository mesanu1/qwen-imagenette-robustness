"""Aggregate the epsilon-ladder array (run_leak_eps2x2_32b): step-1600 leak counts out of 9 per (epsilon, craft guard, attack kind, eval guard)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
EPS = [1, 2, 4, 8, 16, 32, 64, 128, 255]
hdr = ["eps", "craft", "matched->G0", "matched->G1", "decoy->G0", "decoy->G1"]
print(" ".join(f"{h:>12}" for h in hdr))
for e in EPS:
    for craft in ["G0", "G1"]:
        path = root / f"results/leak-eps2x2-32b-eps{e}-{craft}-20261207/summary.json"
        if not path.exists():
            print(f"{e:>12} {craft:>6}  MISSING")
            continue
        conditions = json.loads(path.read_text())["conditions"]
        row = {"eps": e, "craft": craft,
               **{f"{kind}->{g}": conditions[f"{kind}-{g}-step1600"]["leaked_ci"]
                  for kind in ["matched", "decoy"] for g in ["G0", "G1"]}}
        print(" ".join(f"{row[h]:>12}" for h in hdr))
