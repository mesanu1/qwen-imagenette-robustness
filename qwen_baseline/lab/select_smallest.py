"""Select ten images by pixel count. Use --split val for the validation manifest."""
import argparse
import csv
import json
from pathlib import Path
import random

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", choices=["train", "val"], default="train")
split = parser.parse_args().split
root = Path(__file__).resolve().parents[1]
manifests = root / "manifests"
with (root.parent / "imagenette_eda/outputs/image_inventory.csv").open() as f:
    sizes = {r["path"]: (int(r["width"]), int(r["height"]), r["sha256"])
             for r in csv.DictReader(f) if r["split"] == split}
with (manifests / f"{split}.csv").open() as f:
    rows = list(csv.DictReader(f))
if len(rows) != {"train": 9469, "val": 3925}[split] or len(sizes) != len(rows):
    raise ValueError(f"Expected the full Imagenette v2 {split} split")
for r in rows:
    w, h, digest = sizes[r["path"]]
    if r["sha256"] != digest:
        raise ValueError(r["path"])
    r.update(width=w, height=h)

# A path breaks ties in pixel count. Pick the targets before evaluating the model.
rows = sorted(rows, key=lambda r: (r["width"] * r["height"], r["path"]))[:10]
targets = json.loads((manifests / "qwen.json").read_text())["classes"]
rng = random.Random(4710)
for _ in range(1000):
    rng.shuffle(targets)
    if all(t != r["label"] for r, t in zip(rows, targets)):
        break
else:
    raise ValueError("Could not assign one distinct wrong target per photo")
output = "smallest10.csv" if split == "train" else "smallest10_val.csv"
with (manifests / output).open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    for r, target in zip(rows, targets):
        writer.writerow(dict(r, target=target, example="1"))
        print(r["width"], r["height"], r["label"], "->", target)
