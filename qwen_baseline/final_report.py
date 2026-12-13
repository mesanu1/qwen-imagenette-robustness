"""Primary 8-bit results for the paired Imagenette study. Only the standard library is needed."""
from collections import defaultdict
import csv
import random

NAMES = {
    "A0": "Full-prompt PGD", "A1": "Image-only PGD", "A2": "Single-question PGD",
    "A3": "Multi-question PGD", "A4": "CroPA", "A5": "FGSM", "A6": "Auto-PGD",
    "A7": "PGD with C&W margin",
}


def rate(n, total):
    return f"{n}/{total} ({n / total:.2%})" if total else "n/a"


def paired_gaps(folder, plan, comparisons):
    # Pair predictions by image. Invalid answers are failures for either objective.
    groups = defaultdict(list)
    hits = defaultdict(dict)
    with (folder / "answers.csv").open() as f:
        for row in csv.DictReader(f):
            if row["view"] != "uint8" or row["clean"] != row["label"]:
                continue
            i, number = int(row["index"]), int(row["case"])
            if number == -1:
                groups[row["label"]].append(i)
                continue
            case = plan["cases"][number]
            pred = row["prediction"]
            targeted = case["targeted"]
            success = pred == row["target"] if targeted else bool(pred) and pred != row["label"]
            hits[case["study_id"], targeted, int(row["step"])][i] = int(success)

    ids = [i for group in groups.values() for i in group]
    if not ids:
        return []
    results = []
    for left, right, step in comparisons:
        for targeted in [False, True]:
            a, b = hits[left, targeted, step], hits[right, targeted, step]
            diff = {i: a[i] - b[i] for i in ids}
            # Reset the seed so every contrast sees the same paired, within-class draws.
            rng = random.Random(4710)
            scale = 100 / len(ids)
            samples = []
            for _ in range(10000):
                total = sum(sum(map(diff.get, rng.choices(g, k=len(g)))) for g in groups.values())
                samples.append(scale * total)
            samples.sort()
            goal = "targeted" if targeted else "untargeted"
            results.append([left, right, step, goal, len(ids), sum(diff.values()) * scale,
                            samples[249], samples[9749]])
    return results


def report(folder, plan, counts, timings):
    cases = plan["cases"]
    names = ["noise" if c["study_id"] == "noise" else
             c["study_id"] + ("_targeted" if c["targeted"] else "_untargeted") for c in cases]
    with (folder / "runtime.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "gpu", "width", "height", "total_seconds", *names, "scoring_seconds"])
        writer.writerows(timings)
    seconds = sum(t[5] for t in timings)
    devices = ", ".join(sorted({t[2] for t in timings}))
    train = plan["dataset"] == "small_check"
    lines = ["## Training check" if train else "## Matched validation results", "",
             f"{len(timings)} images on {devices}. Mean processing time was {seconds/len(timings):.1f} seconds "
             f"per image, including all cases and scoring. Total worker time was {seconds/3600:.2f} hours "
             "excluding queue, startup and reporting.", ""]
    if train:
        lines += ["This training check is excluded from the validation results.", ""]
    clean = counts[-1, "clean", 0, "uint8"]
    noise = counts[0, "random_noise", 1, "uint8"]
    lines += [f"Clean accuracy was {rate(clean['correct'], clean['n'])}. "
              f"Random-noise accuracy was {rate(noise['correct'], noise['n'])}.", "",
              "Success uses images correctly classified when clean. Invalid answers count as failures. "
              "Only A0 used the exact evaluation prompt during optimization.", "",
              "| Method | Step | Any wrong class, untargeted | Exact target, targeted |",
              "|---|---:|---:|---:|"]
    # Pair both objectives in one row. Keep the two longer endpoints separate.
    results = {}
    for number, case in enumerate(cases):
        name = case["study_id"]
        if name == "noise":
            continue
        for step in case["params"].get("checkpoints", [1]):
            results[name, step, case["targeted"]] = counts[number, case["method"], step, "uint8"]

    checkpoint = 3 if plan["pilot"] else 200
    primary = [(name, 1 if name == "A5" else checkpoint) for name in NAMES]
    if not plan["pilot"]:
        primary += [("A3", 1000), ("A4", 1000)]
    with (folder / "study.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "method", "step", "n", "eligible", "untargeted_wrong", "targeted_hits",
                         "untargeted_invalid", "targeted_invalid", "untargeted_correct", "targeted_correct"])
        for name, step in primary:
            u, t = results[name, step, False], results[name, step, True]
            n = clean["correct"]
            if u["eligible"] != n or t["assigned"] != n:
                raise ValueError("Mismatched clean denominators")
            writer.writerow([name, NAMES[name], step, clean["n"], n, u["wrong"], t["hits"],
                             u["invalid"], t["invalid"], u["correct"], t["correct"]])
            lines.append(f"| {name} {NAMES[name]} | {step} | {rate(u['wrong'], n)} | {rate(t['hits'], n)} |")

    if not train:
        contrasts = [("A0", "A2", 200), ("A0", "A1", 200), ("A3", "A4", 200), ("A3", "A4", 1000)]
        gaps = paired_gaps(folder, plan, contrasts)
        lines += ["", "## Paired success-rate differences", "",
                  "Positive values favor the first method. Intervals use 10,000 paired bootstrap samples "
                  "stratified by source class, with seed 4710.", "",
                  "| Comparison | Step | Objective | Difference (pp) | 95% interval (pp) |",
                  "|---|---:|---|---:|---:|"]
        with (folder / "paired.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["first", "second", "step", "objective", "eligible", "difference_pp", "low_pp", "high_pp"])
            writer.writerows(gaps)
            for a, b, step, goal, _, delta, lo, hi in gaps:
                lines.append(f"| {a} minus {b} | {step} | {goal} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    return lines
