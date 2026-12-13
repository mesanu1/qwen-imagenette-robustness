"""Show the completed images while other C&W workers are still running."""
import json
from pathlib import Path
import sys


def show(folder):
    plan = json.loads((folder / "plan.json").read_text())
    done = 0
    for i, row in enumerate(plan["images"]):
        path = folder / f"shard{i % plan['shards']}" / f"{i}.json"
        if not path.is_file():
            continue
        done += 1
        image = json.loads(path.read_text())
        clean = image["clean"]["uint8"]["prediction"] or "(invalid)"
        print(f"\n{row['label']}   clean={clean}   target={row['target']}")
        for result in image["records"]:
            method = plan["cases"][result["case"]]["method"]
            trace = result["trace"]
            # Later checkpoints can repeat an early winner, including the original.
            steps = trace[-1]["step"]
            last = result["checkpoints"][max(result["checkpoints"], key=int)]
            answer = last["uint8"]["prediction"] or "(invalid)"
            initial = trace[0]["surrogate_prediction"] or "(tie)"
            print(f"  {method:20} {steps:3} updates   initial={initial:16} "
                  f"max change={last['uint8_linf_255']:3}/255   answer={answer}")
    print(f"\n{done}/{len(plan['images'])} images complete")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results"
    job = sys.argv[1]
    for marker in root.glob("small_cw_200-*/array.txt"):
        if marker.read_text().strip() == job:
            show(marker.parent)
            break
    else:
        raise SystemExit(f"No small_cw_200 run for job {job}")
