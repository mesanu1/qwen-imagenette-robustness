"""Run python3 progress.py --watch in a Bouchet terminal. Ctrl-C stops the display."""
import argparse
import getpass
import json
from pathlib import Path
import subprocess
import sys
import time

RESULTS = Path(__file__).resolve().parent / "results"


def bar(done, total, width=24):
    filled = width * done // total
    # Don't round a nearly finished run up to 100%.
    pct = done * 1000 // total / 10
    return f"[{'#' * filled}{'-' * (width - filled)}] {pct:5.1f}%  {done:,}/{total:,}"


def read_id(path):
    return path.read_text().strip().split(";")[0] if path.is_file() else ""


def queue():
    # One scheduler query per refresh for the whole account, including non-project jobs.
    fmt = "%i|%F|%j|%P|%T|%M|%l|%R|%S|%E"
    text = subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-o", fmt],
                                   text=True, timeout=15)
    return [line.split("|", 9) for line in text.splitlines() if line.strip()]


def details(folder, active):
    plan = json.loads((folder / "plan.json").read_text())
    cases = plan["cases"]
    steps = [0 if case["method"] == "random_noise" else
             case["params"].get("steps", 1) * case["params"].get("binary_search_steps", 1)
             for case in cases]
    total = len(plan["images"])
    shards = plan["shards"]
    saved = partial = 0
    current = []
    # Numeric JSON records are renamed into place only after all scores have been saved.
    for shard in range(shards):
        part = folder / f"shard{shard}"
        if (part / "complete.txt").is_file():
            saved += len(range(shard, total, shards))
            continue
        status = part / "progress.txt"
        if not status.is_file():
            saved += sum(1 for f in part.glob("*.json") if f.stem.isdecimal())
            continue
        info = json.loads(status.read_text())
        index, number, step = info["index"], info["case"], info["step"]
        # Each shard processes its strided image list in order, including after a requeue.
        saved += index // shards
        if (part / f"{index}.json").is_file():
            saved += 1
            continue
        if steps:
            partial += sum(steps[:number]) + min(step, steps[number])
        if not active:
            continue
        label = plan["images"][index]["label"]
        phase = info["stage"]
        prefix = f"  Shard {shard}  " if shards > 1 else "  "
        line = f"{prefix}Image {index+1}/{total}  {label}"
        if phase == "clean":
            line += "  clean prediction"
        else:
            case = cases[number]
            params = case["params"]
            mode = "with text" if params.get("prompts") or params.get("prompt") or params.get("system_prompt") else "image only"
            if "study_id" in case:
                mode = case["study_id"]
            line += f"  {number+1}/{len(cases)} {case['method']}  {mode}"
            if case["targeted"]:
                line += "  target " + params.get("target", plan["images"][index]["target"])
            if phase == "scoring":
                line += "  scoring"
            elif steps[number] > 1:
                line += f"  step {step:,}/{steps[number]:,}"
        age = max(0, int(time.time() - status.stat().st_mtime))
        current.append(f"{line}  ({age}s ago)")

    lines = [f"{plan['name']}  |  job {read_id(folder/'array.txt')}"]
    if sum(steps) and not plan["stop_on_change"]:
        units = sum(steps)
        lines.append("  Updates  " + bar(saved * units + partial, total * units))
    lines.append("  Saved    " + bar(saved, total) + " images")
    if (folder / "report.md").exists() and saved == total:
        lines.append(f"  Report   results/{folder.name}/report.md")
    return lines + current


def dashboard(jobs, selected=None):
    runs = {}
    for marker in RESULTS.glob("*/array.txt"):
        folder = marker.parent
        for job in (read_id(marker), read_id(folder / "report.txt")):
            if job:
                runs[job] = folder

    if selected:
        jobs = [j for j in jobs if j[1] == selected or j[0] == selected]
    lines = [time.strftime("Bouchet  |  %a %b %d  %H:%M:%S %Z"), ""]
    if jobs:
        lines.append(f"{'JOB':<17} {'NAME':<19} {'PARTITION':<11} {'STATE':<11} {'ELAPSED':>9}  LIMIT")
    else:
        lines.append("No matching active jobs." if selected else "No active Slurm jobs.")
    active = set()
    by_run = []
    for job, parent, name, part, state, elapsed, limit, reason, start, *deps in jobs:
        partitions = part.split(",")
        group = part if len(partitions) == 1 else f"{len(partitions)} queues"
        lines.append(f"{job:<17} {name:<19} {group:<11} {state:<11} {elapsed:>9}  {limit}")
        if len(partitions) > 1:
            lines.append("  " + ", ".join(partitions))
        folder = runs.get(parent)
        if folder and folder not in by_run:
            by_run.append(folder)
        if state == "RUNNING" and folder and parent == read_id(folder/"array.txt"):
            active.add(folder)
        if state == "PENDING":
            why = reason.strip("()")
            # A GPU array can wait for setup, and the report waits for the array.
            if why == "Dependency" and deps and deps[0].startswith("afterok:"):
                # Slurm uses '?' when any one of the setup jobs can release the array.
                ids = [d.split(":")[1].split("(")[0].split("_")[0] for d in deps[0].split("?")]
                why += " on job " + " or ".join(ids)
            elif why == "Dependency" and folder and parent == read_id(folder/"report.txt"):
                why += " on job " + read_id(folder/"array.txt")
            estimate = start.replace("T", " ") if start not in ("N/A", "Unknown", "None", "") else "unknown"
            lines.append(f"  Waiting: {why}  |  Estimated start: {estimate}")
    if selected and selected in runs and runs[selected] not in by_run:
        by_run.append(runs[selected])
    if not selected and not by_run and runs:
        last = max(set(runs.values()), key=lambda p: (p/"array.txt").stat().st_mtime)
        lines += ["", "Most recent recorded experiment"]
        by_run.append(last)
    for folder in by_run:
        try:
            lines += [""] + details(folder, folder in active)
        except (OSError, ValueError, KeyError, IndexError) as error:
            lines.append(f"  Progress unavailable for {folder.name}: {error}")
    if by_run:
        lines += ["", "Updates count optimization steps. Saved counts fully scored examples."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", help="Optional Slurm job or array number")
    parser.add_argument("--watch", action="store_true", help="Refresh every 30 seconds")
    args = parser.parse_args()
    while True:
        try:
            output = dashboard(queue(), args.job)
        except (OSError, subprocess.SubprocessError) as error:
            output = f"Cannot read Slurm on this host: {error}"
        if args.watch and sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(output, flush=True)
        if not args.watch:
            return
        print("\nRefreshing every 30s. Ctrl-C exits this view and leaves jobs running.", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
