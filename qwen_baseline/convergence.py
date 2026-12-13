"""Compare independent Auto-PGD budgets for each photo."""
import csv
import json


def stable_budget(rows):
    # A shorter run may outperform a longer one. Check all later budgets too.
    peak = max(r["gain"] for r in rows)
    if peak <= 0:
        return None
    for i, row in enumerate(rows):
        if all(r["gain"] >= 0.95 * peak for r in rows[i:]):
            return row["steps"]
    return None


def report(folder, plan):
    lines = ["", "## Convergence by image", "",
             "Each step budget starts from the original photo with a fresh Auto-PGD schedule.",
             "First wrong is the smallest budget producing a valid wrong class after 8-bit rounding "
             "on a clean-correct image. Stable 95% is the smallest budget whose image-only loss gain "
             "and all later gains reach 95% of the largest gain observed for that image. "
             "A dash means no qualifying run. A value at the final budget alone cannot establish a plateau.", "",
             "| Class | Original | Qwen input | Visual tokens | First wrong | Stable 95% | All wrong budgets |",
             "|---|---|---|---:|---:|---:|---|"]
    images, budgets = [], []
    for i, row in enumerate(plan["images"]):
        path = folder / f"shard{i % plan['shards']}" / f"{i}.json"
        data = json.loads(path.read_text())
        clean = data["clean"]["uint8"]
        info = dict(index=i, label=row["label"], path=row["path"], device=data["device"],
                    original="%dx%d" % tuple(data["input_size"]),
                    processed="%dx%d" % tuple(clean["processed_size"]),
                    tokens=clean["image_tokens"], clean=clean["prediction"])
        trials, wrong = [], []
        for case, run in zip(plan["cases"], data["records"]):
            steps = case["params"]["steps"]
            trace = run["trace"]
            if len(trace) != steps + 1:
                raise ValueError(f"Incomplete trace for {row['path']} at {steps} steps")
            scores = run["checkpoints"][str(steps)]
            pred = scores["uint8"]["prediction"]
            if clean["prediction"] == row["label"] and pred and pred != row["label"]:
                wrong.append(steps)
            trials.append(dict(**info, steps=steps, seconds=run["seconds"],
                               start_loss=trace[0]["loss"], best_loss=trace[-1]["best_loss"],
                               gain=trace[-1]["best_loss"] - trace[0]["loss"],
                               best_step=trace[-1]["best_step"], prediction=pred,
                               float_prediction=scores["float"]["prediction"],
                               linf_255=scores["uint8_linf_255"]))
        budgets.extend(trials)
        first = min(wrong, default=None)
        stable = stable_budget(trials)
        errors = ", ".join(map(str, wrong))
        images.append(dict(**info, first_wrong=first, stable_95=stable, wrong_budgets=errors))
        lines.append(f"| {row['label']} | {info['original']} | {info['processed']} | {info['tokens']} "
                     f"| {first or '–'} | {stable or '–'} | {errors or '–'} |")
    for name, rows in [("convergence.csv", images), ("budgets.csv", budgets)]:
        with (folder / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return lines
