"""Preview a named experiment, or freeze its code and inputs and submit it to Slurm."""
import argparse
import csv
import inspect
import json
import math
from pathlib import Path
import runpy
import shutil
import subprocess
from datetime import datetime

import attacks

ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"
# The lab copy has its own environment, GPU queues and Slurm account.
LAB = ROOT == Path("/nfs/roberts/project/pi_ag245/mae73/CPSC4710/qwen_baseline")


def images(dataset, classes):
    source = {"pairs": "dev", "example": "repeat"}.get(dataset, dataset)
    with (MANIFESTS / f"{source}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if dataset == "example":
        return rows[:1]
    if dataset == "pairs":
        return [dict(row, target=c) for row in rows for c in classes if row["label"] != c]
    return rows


def plan_for(args):
    recipe = ROOT / "experiments" / f"{args.name}.py"
    cfg = runpy.run_path(str(recipe))
    base = json.loads((MANIFESTS / "qwen.json").read_text())
    size = args.model or cfg["model"]
    study = args.name == "final"
    calibrate = getattr(args, "calibrate", False)
    if calibrate and (not study or args.pilot):
        raise ValueError("Use --calibrate only with final and without --pilot")
    if study and (size != "4B" or args.image_only or args.classification_prompt
                  or args.prompt is not None or args.system_prompt is not None):
        raise ValueError("The final study fixes the 4B model and all prompt conditions")
    dataset = cfg["dataset"]
    if study and (args.pilot or calibrate):
        dataset = "small_check"  # Keep timing and pipeline checks on training data.
    if study and dataset == cfg["dataset"]:
        rows = cfg["select_images"](images, base["classes"])
    else:
        rows = images(dataset, base["classes"])
    shards = args.shards or cfg["shards"]
    if size == "32B" and args.shards is None and cfg["dataset"] == "dev":
        shards = max(8, shards)
    if args.pilot or calibrate:
        rows, shards = rows[:1], 1
    if not 1 <= shards <= len(rows):
        raise ValueError("Use between one shard and the number of examples")
    cases = []

    # The same short recipe drives both preview and submission. No model loads here.
    def run(method, study_id=None, **params):
        if method is None:
            return  # A clean prediction is always saved for every image.
        if args.image_only:
            params.pop("prompt", None)
            params.pop("system_prompt", None)
        if args.classification_prompt or args.prompt is not None:
            params["prompt"] = base["prompt"] if args.classification_prompt else args.prompt
        if args.system_prompt is not None:
            params.pop("system_prompts", None)
            params["system_prompt"] = args.system_prompt
        if args.pilot and "steps" in params:
            params["steps"] = min(3, params["steps"])
            params["checkpoints"] = [params["steps"]]
        signature = inspect.signature(method)
        if "prompts" in signature.parameters:
            if args.image_only or "prompt" in params:
                raise ValueError("CroPA uses the question list in the experiment file")
            for key in ["prompt_step_size", "prompt_interval", "seed"]:
                params.setdefault(key, signature.parameters[key].default)
            prompts = params.get("prompts")
            systems = attacks._check_cropa(prompts, params["prompt_step_size"], params["prompt_interval"],
                                            params.get("system_prompts"), params.get("system_prompt"))
            if args.pilot:
                params["prompt_interval"] = 1  # Exercise prompt updates even in three steps.
            if any(base["prompt"].strip() in q for q in [*prompts, *(systems or [])]):
                raise ValueError("Keep the classification question out of CroPA optimization")
        cw = "kappa" in signature.parameters
        l2 = method in (attacks.targeted_cw_l2, attacks.untargeted_cw_l2)
        if "classes" in signature.parameters:
            # Freeze the same score vocabulary as the evaluation task, without the prompt.
            params["classes"] = base["classes"]
        if cw:
            kappa = params.setdefault("kappa", 0.)
            if not math.isfinite(kappa) or kappa < 0:
                raise ValueError("Use a nonnegative, finite kappa")
        if l2:
            for key in ["binary_search_steps", "initial_c", "lr"]:
                params.setdefault(key, signature.parameters[key].default)
            if args.pilot:
                params["binary_search_steps"] = 1
            rounds = params["binary_search_steps"]
            if not isinstance(rounds, int) or rounds < 1:
                raise ValueError("Use a positive integer number of C&W search rounds")
            if any(not math.isfinite(params[k]) or params[k] <= 0 for k in ["initial_c", "lr"]):
                raise ValueError("Use positive finite initial_c and lr")
        targeted = "target" in signature.parameters
        vision_only = method is attacks.untargeted_veattack
        noise = method is attacks.random_noise
        if noise:
            label = {}
        elif vision_only:
            if "prompt" in params or "system_prompt" in params:
                raise ValueError("VEAttack uses the vision encoder alone. Remove any prompt overrides.")
            if not isinstance(params.setdefault("seed", 0), int):
                raise ValueError("VEAttack needs an integer seed for its random start")
            label = {}
        elif targeted:
            if any(params.get("target", r["target"]) not in base["classes"] or
                   params.get("target", r["target"]) == r["label"] for r in rows):
                raise ValueError("Choose a different, valid target for each image")
            label = {"target": params.get("target", rows[0]["target"])}
        elif "prompts" in params and not study:
            label = {}  # Untargeted CroPA gets its references from clean answers.
        else:
            label = {"label": rows[0]["label"]}
        signature.bind(None, None, None, **{**params, **label})
        if getattr(attacks, method.__name__) is not method:
            raise ValueError("Import the attack function from attacks.py")
        if "steps" in params:
            steps = params["steps"]
            total = steps * params.get("binary_search_steps", 1)
            points = params.setdefault("checkpoints", [total])
            # Auto-PGD sets its own step size.
            if "step_size" in params and not 0 < params["step_size"] <= 1:
                raise ValueError("Use a PGD step size in (0, 1]")
            if not isinstance(steps, int) or steps < 1:
                raise ValueError("Use a positive integer number of steps")
            if (not points or any(not isinstance(t, int) or t < 1 for t in points)
                    or points != sorted(set(points)) or points[-1] != total):
                raise ValueError("Use increasing integer checkpoints ending at the total update count")
        if not l2 and not 0 <= params["epsilon"] <= 1:
            raise ValueError("Use epsilon in [0, 1]")
        case = dict(method=method.__name__, targeted=targeted, params=params)
        if study:
            if (params.get("prompt") == base["prompt"]) != (study_id == "A0"):
                raise ValueError("Only A0 should optimize on the evaluation prompt")
            case["study_id"] = study_id
            if not targeted and "prompts" in params:
                case["use_true_label"] = True
        if vision_only:
            case["vision_only"] = True
        cases.append(case)

    if study:
        cfg["experiment"](run, base["prompt"])
    else:
        cfg["experiment"](run)
    if args.pilot and args.name == "apgd_convergence":
        cases = cases[:2]  # The pilot clips all longer budgets to three steps.
    if args.pilot and cfg.get("stop_on_change"):
        cases = cases[:1]
    return dict(name=args.name, **base["models"][size], classes=base["classes"],
                evaluation_prompt=base["prompt"], generation=base["generation"],
                dataset=dataset, images=rows, shards=shards, cases=cases,
                pilot=args.pilot, stop_on_change=cfg.get("stop_on_change", False),
                time_limit="00:30:00" if args.pilot or calibrate else cfg.get("time_limit", "08:00:00"))


def submit(folder, plan, after=None):
    # The array and its report use frozen files even if another recipe is edited later.
    shards = plan["shards"]
    mem = "192G" if "32B" in plan["model"] else "96G"
    limit = plan["time_limit"]
    command = ["sbatch", "--parsable", f"--job-name={plan['name']}", f"--mem={mem}",
               f"--time={limit}", f"--array=0-{shards-1}%4",
               str(folder / "code/cluster.sbatch"), str(folder)]
    if plan["name"] == "final":
        # Command-line options override the lab script's mixed H200/B200 default.
        command[1:1] = ["--partition=gpu_h200", "--gres=gpu:h200:1"]
    if after:
        command[1:1] = [f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"]
    job = subprocess.check_output(command, cwd=ROOT, text=True).strip().split(";")[0]
    (folder / "array.txt").write_text(job + "\n")
    print(f"Array {job} submitted. Results in {folder}", flush=True)
    report = subprocess.check_output(["sbatch", "--parsable", "--job-name=imagenette-summary",
              "--account=pi_ag245" if LAB else "--account=cpsc4710",
              "--partition=day", "--mem=4G", "--time=00:15:00",
              f"--dependency=afterok:{job}", "--kill-on-invalid-dep=yes",
              "--output=logs/summary-%j.out", "--error=logs/summary-%j.err",
              str(folder / "code/report.sbatch"), str(folder)], cwd=ROOT, text=True).strip()
    (folder / "report.txt").write_text(report + "\n")
    print(f"Summary job {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(p.stem for p in (ROOT / "experiments").glob("*.py")))
    parser.add_argument("--model", choices=["4B", "8B", "32B"])
    parser.add_argument("--shards", type=int)
    parser.add_argument("--after", type=int, help="Wait for this Slurm setup job to succeed")
    parser.add_argument("--pilot", action="store_true", help="One example, at most three updates per case")
    parser.add_argument("--calibrate", action="store_true", help="Final study only, full schedule on one training image")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image-only", action="store_true", help="Remove all optimization text")
    group.add_argument("--prompt", help="Override the user text during optimization")
    group.add_argument("--classification-prompt", action="store_true", help="Reproduce prompt-aware optimization")
    parser.add_argument("--system-prompt", help="Optional system text during optimization")
    parser.add_argument("--submit", action="store_true", help="Actually queue this run on Bouchet")
    args = parser.parse_args()
    if args.image_only and args.system_prompt is not None:
        parser.error("--image-only cannot include a system prompt")
    if args.shards is not None and args.shards < 1:
        parser.error("Use a positive number of shards")
    plan = plan_for(args)
    print(plan["name"], plan["model"], plan["dataset"], len(plan["images"]), "examples,",
          plan["shards"], "shards,", len(plan["cases"]), "settings plus clean")
    if args.name == "final":
        print("H200 only. A0 uses the exact instruction, A1 uses no text, A3/A4 use ten questions.")
        print("All other attacks use Q1. No system prompt. The noise control runs once per image.")
        print("Image updates:", len(plan["images"]) * sum(c["params"].get("steps", 1)
              for c in plan["cases"] if c["study_id"] != "noise"))
    if plan["name"] == "apgd_convergence":
        print("Independent budgets:", [case["params"]["steps"] for case in plan["cases"]])
    preview = plan["cases"] if args.name == "final" else plan["cases"][:6]
    for case in preview:
        p = case["params"]
        if "study_id" in case:
            print(case["study_id"], case["method"], p.get("steps", 1), "steps",
                  "checkpoints", p.get("checkpoints", [1]))
            continue
        mode = "with context" if p.get("prompts") or p.get("prompt") or p.get("system_prompt") else "image only"
        print(case["method"], "vision encoder only" if case.get("vision_only") else mode, p)
    if not args.submit:
        print("Preview only. Add --submit on Bouchet to queue this experiment.")
        return
    if LAB:
        ready = (ROOT / ".course-venv/ready").is_file() or (ROOT / ".venv/ready").is_file()
        data = ROOT.parent / "imagenette_eda/data/imagenette2"
        if plan["dataset"] == "small_check" and (ROOT.parent / "small_check").is_dir():
            data = ROOT.parent / "small_check"
        if not ready and not args.after:
            parser.error("The lab environment is missing")
        if not (data / plan["images"][0]["path"]).is_file():
            parser.error("The selected dataset is missing")
        snapshot = "models--" + plan["model"].replace("/", "--")
        if not (ROOT.parent / "hf_cache/hub" / snapshot / "snapshots" / plan["revision"] / "config.json").is_file():
            parser.error("The selected model is missing from the private lab cache")
    elif not (ROOT / "env.tar.gz").is_file() or not (ROOT.parent / "imagenette_eda/data/imagenette2.tgz").is_file():
        parser.error("The Bouchet environment or Imagenette archive is missing")
    suffix = "-pilot" if args.pilot else "-calibration" if args.calibrate else ""
    folder = ROOT / "results" / f"{args.name}{suffix}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    (folder / "code").mkdir(parents=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    for name in ["attacks.py", "runner.py", "summary.py", "cluster.sbatch", "report.sbatch", "submit.py"]:
        source = ROOT / "lab" if LAB and name == "cluster.sbatch" else ROOT
        shutil.copy2(source / name, folder / "code")
    if args.name == "apgd_convergence":
        shutil.copy2(ROOT / "convergence.py", folder / "code")
    if args.name == "final":
        shutil.copy2(ROOT / "final_report.py", folder / "code")
    shutil.copy2(ROOT / "experiments" / f"{args.name}.py", folder / "code/recipe.py")
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if (ROOT.parent / ".git").is_dir():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        (folder / "git-version.txt").write_text(revision)
    submit(folder, plan, args.after)


if __name__ == "__main__":
    main()
