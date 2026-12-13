"""Build a per-example CSV and a short report from a completed experiment folder."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys


def percent(hits, total):
    return f"{hits / total:.2%}" if total else "n/a"


def context_name(case):
    if case["method"] == "random_noise":
        return "random noise"
    if case.get("study_id") == "A0":
        return "exact evaluation prompt"
    if case.get("vision_only"):
        return "vision encoder only"
    p = case["params"]
    if "prompts" in p:
        count = len(p.get("system_prompts") or []) or int(bool(p.get("system_prompt")))
        return f"{len(p['prompts'])} questions, {count} system prompts"
    return "with context" if p.get("prompt") or p.get("system_prompt") else "image only"


def summarize(folder):
    plan = json.loads((folder / "plan.json").read_text())
    timings = []
    study = plan["name"] == "final"

    def study_column(number):
        if not study:
            return []
        return ["clean" if number == -1 else plan["cases"][number]["study_id"]]

    extra = ["study_id"] if study else []
    counts = defaultdict(lambda: dict(n=0, correct=0, eligible=0, wrong=0, invalid=0, hits=0, assigned=0))
    for shard in range(plan["shards"]):
        if not (folder / f"shard{shard}/complete.txt").exists():
            raise ValueError(f"Shard {shard} is incomplete")

    with (folder / "answers.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "target", "case", "method", "step", "view",
                         "clean", "prediction", "raw", "source_nll", "target_nll", "linf_255",
                         "l2", "initial_top_class", "selected_margin", "margin_met", *extra])
        for i, row in enumerate(plan["images"]):
            part = folder / f"shard{i % plan['shards']}"
            record = json.loads((part / f"{i}.json").read_text())
            if (record["index"], record["path"], record["label"]) != (i, row["path"], row["label"]):
                raise ValueError(f"Record mismatch at {i}")
            cases = record["records"]
            if study:
                timings.append([i, row["path"], record["device"], *record["input_size"],
                                record["seconds"], *[case["seconds"] for case in cases],
                                sum(case["scoring_seconds"] for case in cases)])
            if not plan["stop_on_change"] and len(cases) != len(plan["cases"]):
                raise ValueError(f"Missing settings at {i}")
            clean = dict(case=-1, target="", checkpoints={"0": record["clean"]})
            for position, result in enumerate([clean] + cases, -1):
                number, target = result["case"], result["target"]
                if study and (number != position or (number >= 0 and target != row["target"])):
                    raise ValueError(f"Unexpected case or target at image {i}")
                method = "clean" if number == -1 else plan["cases"][number]["method"]
                if number >= 0:
                    params = plan["cases"][number]["params"]
                    if sorted(map(int, result["checkpoints"])) != params.get("checkpoints", [1]):
                        raise ValueError(f"Missing checkpoint at {i}")
                for step, scores in result["checkpoints"].items():
                    diagnostic = ["", "", ""]
                    if number >= 0 and "classes" in params:
                        # C&W can stop before a requested checkpoint if its margin is already met.
                        trace = result["trace"]
                        state = trace[min(int(step), len(trace) - 1)]
                        chosen = trace[state["best_step"]] if params.get("use_best", True) else state
                        diagnostic = [trace[0]["surrogate_prediction"], chosen["margin"],
                                      chosen["surrogate_success"]]
                    for view in ["uint8", "float"]:
                        before = record["clean"][view]["prediction"]
                        answer = scores[view]
                        pred = answer["prediction"]
                        change = scores["uint8_linf_255"] if view == "uint8" else scores["float_linf"] * 255
                        writer.writerow([i, row["path"], row["label"], target, number, method, step, view,
                                         before, pred, answer["raw"], answer["source_nll"],
                                         answer.get("target_nll", ""), change, scores.get(view + "_l2", ""),
                                         *diagnostic, *study_column(number)])
                        c = counts[number, method, int(step), view]
                        c["n"] += 1
                        c["correct"] += pred == row["label"]
                        if before == row["label"]:
                            c["eligible"] += 1
                            c["wrong"] += bool(pred) and pred != before
                            c["invalid"] += not pred
                            if number >= 0 and plan["cases"][number]["targeted"]:
                                c["assigned"] += 1
                                c["hits"] += pred == target

    lines = [f"# {plan['name']} — {plan['model']}", "",
             "Accuracy is the fraction classified correctly out of all examples. "
             "Wrong categories, invalid answers and exact target hits use only initially correct examples. "
             "Untargeted success means any valid wrong category. Targeted success requires the assigned class.", "",
             "| Case | Method | Context | Step | View | Correct / total | Accuracy | Clean correct | Wrong category | Invalid | Targeted success |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    with (folder / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "method", "step", "view", "n", "correct", "eligible", "wrong", "invalid",
                         "hits", "assigned", "accuracy", "wrong_rate", "invalid_rate", "target_rate", *extra])
        for key, c in counts.items():
            rates = [percent(c["correct"], c["n"]), percent(c["wrong"], c["eligible"]),
                     percent(c["invalid"], c["eligible"]), percent(c["hits"], c["assigned"])]
            number, method, step, view = key
            writer.writerow([*key, *c.values(), *rates, *study_column(number)])
            context = "evaluation" if number < 0 else context_name(plan["cases"][number])
            fields = [study_column(number)[0] if study else number, method, context, step, view, f"{c['correct']}/{c['n']}",
                      rates[0], c["eligible"], *rates[1:]]
            lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines += ["", "## Settings", ""]
    for i, case in enumerate(plan["cases"]):
        p = case["params"]
        mode = context_name(case)
        alpha = f", step size {p['step_size']*255:g}/255" if "step_size" in p else ""
        if "binary_search_steps" in p:
            settings = (f"L2 objective without a per-pixel limit, {p['binary_search_steps']} rounds "
                        f"of {p['steps']} Adam steps, lr {p['lr']}, initial c {p['initial_c']}")
        else:
            settings = f"epsilon {p['epsilon']*255:g}/255{alpha}"
        if "kappa" in p:
            settings += f", kappa {p['kappa']:g}"
        elif "classes" in p:
            settings += ", unclipped margin, all steps"
            if p.get("use_best", True):
                settings += ", best margin so far"
        if not p.get("use_best", True):
            settings += ", current image at each checkpoint"
        if "prompts" in p:
            settings += f", prompt step {p['prompt_step_size']:g} every {p['prompt_interval']} image updates"
            if not case["targeted"]:
                reference = "true class" if case.get("use_true_label") else p.get("label")
                settings += ", reference " + (reference or "clean answer for each sampled context")
            settings += ", current image at each checkpoint"
        lines.append(f"- Case {i} uses {case['method']} ({mode}), {settings}.")
        if case.get("vision_only"):
            lines.append("  The loss is mean cosine distance from the clean image's final pre-merger patches. "
                         "Step 0 is a seeded random start. Success is measured by the held-out classifier.")
    if any("classes" in c["params"] for c in plan["cases"]):
        lines += ["", "Margin scores use the summed log-probabilities of class names. The margin diagnostics in "
                  "answers.csv describe the selected float candidate, before rounding. Success in the table "
                  "uses the greedy classification answer. L2 is in unit RGB coordinates. "
                  "L2-only cases can exceed the pixel limit used for PGD."]
    if plan["name"] == "apgd_convergence":
        from convergence import report
        lines += report(folder, plan)
    if study:
        from final_report import report
        lines = lines[:2] + report(folder, plan, counts, timings) + ["", "## All checkpoints", ""] + lines[2:]
    (folder / "report.md").write_text("\n".join(lines) + "\n")
    print(folder / "report.md")
    return counts


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
