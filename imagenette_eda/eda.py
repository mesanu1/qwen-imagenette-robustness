"""Audit full-size Imagenette and create figures without fitting or running a model."""
import csv
import hashlib
import io
import json
import os
import platform
import random
import socket
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
from PIL import Image, ImageOps

ROOT = Path(os.environ.get("IMAGENETTE_WORKDIR", Path(__file__).resolve().parent))
DATA = ROOT / "data" / "imagenette2"
OUT = ROOT / "outputs"
SEED = 20261018
CLASSES = {
    "n01440764": "Tench", "n02102040": "English springer", "n02979186": "Cassette player",
    "n03000684": "Chain saw", "n03028079": "Church", "n03394916": "French horn",
    "n03417042": "Garbage truck", "n03425413": "Gas pump", "n03445777": "Golf ball",
    "n03888257": "Parachute",
}
COLORS = {"train": "#28678C", "val": "#D77937"}

def inspect_image(path):
    row = {"path": str(path.relative_to(DATA)), "split": path.relative_to(DATA).parts[0],
           "synset": path.parent.name, "class": CLASSES[path.parent.name], "error": ""}
    try:
        raw = path.read_bytes()
        row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        with Image.open(io.BytesIO(raw)) as original:
            row["mode"] = original.mode
            image = ImageOps.exif_transpose(original)
            image.load()
            row.update(width=image.width, height=image.height,
                       aspect_ratio=image.width / image.height,
                       shortest_side=min(image.size), longest_side=max(image.size))
            rgb = image.convert("RGB")
            # Detect decoded duplicates even when metadata or compressed bytes differ.
            row["rgb_sha256"] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row

def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def distribution(values):
    a = np.asarray(values)
    return {"min": float(a.min()), "p05": float(np.quantile(a, .05)),
            "median": float(np.median(a)), "p95": float(np.quantile(a, .95)), "max": float(a.max())}

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "axes.titleweight": "bold", "svg.fonttype": "none"})
    paths = []
    for split in ("train", "val"):
        folders = {p.name for p in (DATA / split).iterdir() if p.is_dir()}
        if folders != set(CLASSES):
            raise RuntimeError(f"Unexpected classes in {split}: {folders}")
        paths.extend(sorted((DATA / split).glob("*/*.JPEG")))
    print(f"Auditing {len(paths)} images", flush=True)
    workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for index, row in enumerate(pool.map(inspect_image, paths), 1):
            rows.append(row)
            if index % 2000 == 0:
                print(f"Decoded {index}/{len(paths)}", flush=True)
    write_rows(OUT / "image_inventory.csv", rows)
    good = [r for r in rows if not r["error"]]
    bad = [r for r in rows if r["error"]]
    counts = Counter((r["split"], r["synset"]) for r in good)
    count_rows = [{"synset": c, "class": name, "train": counts["train", c],
                   "validation": counts["val", c]} for c, name in CLASSES.items()]
    write_rows(OUT / "class_counts.csv", count_rows)
    duplicates = {}
    for key in ("sha256", "rgb_sha256"):
        groups = defaultdict(list)
        for r in good:
            groups[r[key]].append(r)
        duplicate_groups = [[r["path"] for r in g] for g in groups.values() if len(g) > 1]
        cross = [[r["path"] for r in g] for g in groups.values() if len({r["split"] for r in g}) > 1]
        duplicates[key] = {"duplicate_groups": duplicate_groups, "cross_split_groups": cross}
    (OUT / "duplicates.json").write_text(json.dumps(duplicates, indent=2))
    stats = {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
             "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seed": SEED,
             "versions": {"python": platform.python_version(), "numpy": np.__version__,
                          "pillow": PIL.__version__, "matplotlib": matplotlib.__version__},
             "total_files": len(rows), "decoded_images": len(good), "decode_errors": bad,
             "split_counts": dict(Counter(r["split"] for r in good)), "class_counts": count_rows,
             "color_modes": dict(Counter(r["mode"] for r in good)),
             "total_image_bytes": sum(r["bytes"] for r in good),
             "dimensions": {key: distribution([r[key] for r in good]) for key in
                            ("width", "height", "shortest_side", "longest_side", "aspect_ratio")},
             "duplicates": {key: {"groups": len(v["duplicate_groups"]),
                                   "cross_split_groups": len(v["cross_split_groups"])}
                            for key, v in duplicates.items()},
             "hypothetical_center_crop": {str(s): {
                 "images_requiring_upscale": sum(r["shortest_side"] < s for r in good),
                 "percent_requiring_upscale": 100 * sum(r["shortest_side"] < s for r in good) / len(good)}
                 for s in (256, 320, 384, 448)},
             "notes": ["Original folder labels; deliberately corrupted label CSVs are not used.",
                       "Source dimensions are measured after EXIF orientation.",
                       "No model inference or adversarial attacks have been run.",
                       "Resolution diagnostics do not select the final model preprocessing.",
                       "Duplicate audit detects byte-identical and identical RGB pixels, not near-duplicates."]}
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(figsize=(11, 6.4), layout="constrained")
    y = np.arange(10)
    for split, offset, label in (("train", -.19, "Training"), ("val", .19, "Validation")):
        bars = ax.barh(y + offset, [counts[split, c] for c in CLASSES], .35, color=COLORS[split], label=label)
        ax.bar_label(bars, padding=4, fontsize=9)
    ax.set(yticks=y, yticklabels=list(CLASSES.values()), xlabel="Number of decoded images",
           title="Imagenette: class balance by official split")
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts.values()) * 1.16)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "01_class_balance")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for split, label in (("train", "Training"), ("val", "Validation")):
        subset = [r for r in good if r["split"] == split]
        axes[0].hist([r["shortest_side"] for r in subset], bins=np.geomspace(
            min(r["shortest_side"] for r in good), max(r["shortest_side"] for r in good) + 1, 32),
            histtype="step", linewidth=2, label=label, color=COLORS[split])
        axes[1].scatter([r["width"] for r in subset], [r["height"] for r in subset],
                        s=7, alpha=.18, color=COLORS[split], rasterized=True)
    axes[0].axvline(384, color="#333333", ls="--", lw=1.3, label="384 px reference")
    axes[0].set(xscale="log", xlabel="Shorter side (pixels; log scale)", ylabel="Images",
                title="Original image resolution")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(xscale="log", yscale="log", xlabel="Width (pixels; log scale)",
                ylabel="Height (pixels; log scale)", title="Original width and height")
    save(fig, "02_image_dimensions")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ratios = [r["aspect_ratio"] for r in good]
    bins = np.geomspace(min(ratios), max(ratios) + .001, 42)
    for split, label in (("train", "Training"), ("val", "Validation")):
        ax.hist([r["aspect_ratio"] for r in good if r["split"] == split], bins=bins,
                histtype="step", linewidth=2, color=COLORS[split], label=label)
    ax.axvline(1, color="#333333", ls="--", lw=1.3, label="Square")
    ax.set(xscale="log", xlabel="Width / height (log scale)", ylabel="Images",
           title="Imagenette: aspect ratios before preprocessing")
    ax.legend(frameon=False)
    save(fig, "03_aspect_ratios")

    rng = random.Random(SEED)
    selected = []
    for c in CLASSES:
        selected.extend(rng.sample([r for r in good if r["split"] == "val" and r["synset"] == c], 2))
    fig, axes = plt.subplots(5, 4, figsize=(12, 14), layout="constrained")
    for ax, r in zip(axes.flat, selected):
        with Image.open(DATA / r["path"]) as original:
            im = ImageOps.exif_transpose(original).convert("RGB")
            im.thumbnail((420, 300))
            ax.imshow(im)
        ax.set_title(f'{r["class"]}\n{r["width"]} × {r["height"]} px', fontsize=10)
        ax.axis("off")
    fig.suptitle("Imagenette validation examples\nTwo seeded random images per class; aspect ratios preserved", fontsize=15)
    save(fig, "04_example_images")
    write_rows(OUT / "example_image_manifest.csv", selected)

    # A candidate design, not an already-finalized evaluation protocol.
    cross_hashes = {r["rgb_sha256"] for r in good if any(r["path"] in g for g in duplicates["rgb_sha256"]["cross_split_groups"])}
    candidate = []
    rng = random.Random(SEED)
    for split, n, role in (("train", 10, "development_candidate"), ("val", 50, "evaluation_candidate")):
        for c in CLASSES:
            eligible = [r for r in good if r["split"] == split and r["synset"] == c and r["rgb_sha256"] not in cross_hashes]
            # Retain one representative of each identical decoded image within a split.
            unique = list({r["rgb_sha256"]: r for r in eligible}.values())
            for r in rng.sample(unique, n):
                candidate.append({"role": role, "path": r["path"], "class": r["class"],
                                  "synset": c, "rgb_sha256": r["rgb_sha256"], "seed": SEED})
    write_rows(OUT / "candidate_subsets.csv", candidate)
    print(json.dumps(stats, indent=2), flush=True)

if __name__ == "__main__":
    main()
