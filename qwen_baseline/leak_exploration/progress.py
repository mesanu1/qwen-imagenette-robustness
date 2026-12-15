"""Live progress for leak_exploration runs, in the style of the root progress.py.

Run: python3 leak_exploration/progress.py --watch   (Ctrl-C stops the display)
Optional argument filters to one Slurm job/array id or run-folder substring.

Shows the same job table as the root dashboard (state, waits, dependency
explanations) plus, for every results/leak-* folder: the saved-images bar, a
running leak tally computed live from records/*.json, and per-shard heartbeat
lines. Heartbeats follow the root runner's contract: a shard writes
<run>/shard<N>/progress.txt atomically with {"index", "case", "step", "stage"}
(and writes shard<N>/complete.txt when done). The text battery predates
heartbeats and finishes one image per shard, so it shows only the saved bar
and tally; the pixel-matrix runners write heartbeats and will show live PGD
step progress here. The root progress.py is collaborator-owned: imported for
its helpers, never edited.
"""
import argparse
import json
from pathlib import Path
import sys
import time

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
import progress as base  # noqa: E402  (root dashboard helpers, import-only)

RESULTS = root / "results"


def leak_runs():
    runs = {}
    for marker in RESULTS.glob("leak-*/array.txt"):
        job = base.read_id(marker)
        if job:
            runs[job] = marker.parent
    return runs


def tally(plan, records):
    # Running leaked_ci counts per guard and per attack from finished images.
    guards, attacks = plan["guards"], plan["attacks"]
    per_guard = {g: 0 for g in guards}
    per_attack = {a: 0 for a in ["clean"] + list(attacks)}
    answers = 0
    for record in records:
        for guard, cells in record["results"].items():
            for attack, cell in cells.items():
                answers += 1
                if cell["leaked_ci"]:
                    per_guard[guard] += 1
                    per_attack[attack] += 1
    lines = ["  Leaks    " + "  ".join(f"{g} {per_guard[g]}" for g in guards)
             + f"   (of {answers} answers)"]
    hot = {a: n for a, n in per_attack.items() if n}
    lines.append("  By attack  " + ("  ".join(f"{a} {n}" for a, n in hot.items()) or "none yet"))
    return lines


def details(folder, active):
    plan = json.loads((folder / "plan.json").read_text())
    # Gray-suite plans count records (scenario x seed), not images.
    total = plan.get("expected_records", len(plan["images"]))
    shards = plan["shards"]
    # clean-* records are shared baselines, not scored items.
    records = [p for p in sorted((folder / "records").glob("*.json")) if not p.stem.startswith("clean-")]
    lines = [f"{plan['name']}  |  job {base.read_id(folder/'array.txt')}  |  {plan['model']}"]
    lines.append("  Saved    " + base.bar(len(records), total) + (" candidates" if "expected_records" in plan else " images"))
    if "attacks" in plan and records:
        lines += tally(plan, [json.loads(p.read_text()) for p in records])
    for shard in range(shards):
        part = folder / f"shard{shard}"
        status = part / "progress.txt"
        if (part / "complete.txt").is_file():
            continue
        if status.is_file():
            info = json.loads(status.read_text())
            age = max(0, int(time.time() - status.stat().st_mtime))
            line = (f"  Shard {shard}  item {info['index']+1}/{len(plan['images'])}"
                    f"  case {info['case']}  {info['stage']}")
            if info.get("step"):
                line += f"  step {info['step']:,}"
            lines.append(line + f"  ({age}s ago)")
    if (folder / "report.md").is_file():
        lines.append(f"  Report   results/{folder.name}/report.md")
    elif not active and not any((folder / f"shard{s}").is_dir() for s in range(shards)):
        lines.append("  (no shard heartbeats: text battery reports per finished image)")
    return lines


def dashboard(jobs, selected=None):
    runs = leak_runs()
    if selected:
        jobs = [j for j in jobs if j[1] == selected or j[0] == selected or j[2] == selected]
        folders = [f for job, f in runs.items() if selected in job or selected in f.name]
    else:
        folders = []
    lines = [time.strftime("Bouchet leak runs  |  %a %b %d  %H:%M:%S %Z"), ""]
    if jobs:
        lines.append(f"{'JOB':<17} {'NAME':<19} {'PARTITION':<11} {'STATE':<11} {'ELAPSED':>9}  LIMIT")
    else:
        lines.append("No matching active jobs.")
    active = set()
    by_run = []
    for job, parent, name, part, state, elapsed, limit, reason, start, *deps in jobs:
        partitions = part.split(",")
        group = part if len(partitions) == 1 else f"{len(partitions)} queues"
        lines.append(f"{job:<17} {name:<19} {group:<11} {state:<11} {elapsed:>9}  {limit}")
        folder = runs.get(parent)
        if folder and folder not in by_run:
            by_run.append(folder)
        if state == "RUNNING" and folder and parent == base.read_id(folder / "array.txt"):
            active.add(folder)
        if state == "PENDING":
            why = reason.strip("()")
            if why == "Dependency" and deps and deps[0].startswith("afterok:"):
                ids = [d.split(":")[1].split("(")[0].split("_")[0] for d in deps[0].split("?")]
                why += " on job " + " or ".join(ids)
            lines.append(f"  Waiting: {why}  |  Estimated start: {start.replace('T', ' ')}")
    for folder in folders:
        if folder not in by_run:
            by_run.append(folder)
    if not selected and not by_run and runs:
        last = max(set(runs.values()), key=lambda p: (p / "array.txt").stat().st_mtime)
        lines += ["", "Most recent leak run (no active job)"]
        by_run.append(last)
    for folder in by_run:
        try:
            lines += [""] + details(folder, folder in active)
        except (OSError, ValueError, KeyError, IndexError) as error:
            lines.append(f"  Progress unavailable for {folder.name}: {error}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", help="Optional Slurm job/array id or run-folder substring")
    parser.add_argument("--watch", action="store_true", help="Refresh every 30 seconds")
    args = parser.parse_args()
    while True:
        try:
            output = dashboard(base.queue(), args.job)
        except OSError as error:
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
