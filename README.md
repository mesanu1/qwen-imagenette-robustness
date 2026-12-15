# Qwen image robustness on Imagenette

Can small changes to an image lead Qwen3-VL to misclassify it even when the attacker doesn't know the exact classification prompt?

All classification attacks are in [`attacks.py`](qwen_baseline/attacks.py). The [experiment files](qwen_baseline/experiments/) pick functions from that file and set parameters such as the prompt, number of steps, and maximum pixel change. [`runner.py`](qwen_baseline/runner.py) calls them on each image and records Qwen's answers.

## Where to look

| What you need | Where to find it |
| --- | --- |
| Final 180-image study | [`final.py`](qwen_baseline/experiments/final.py) defines the image selection, ten questions, and settings for runs A0–A7. |
| Model versions, class names, and evaluation prompt | [`qwen.json`](qwen_baseline/manifests/qwen.json) |
| Imagenette download and exploratory analysis | [`imagenette_eda/`](imagenette_eda/) |
| Cluster jobs | [Setup](qwen_baseline/setup.sbatch), [lab setup](qwen_baseline/lab/), [submission](qwen_baseline/submit.py), and [progress](qwen_baseline/progress.py) |
| Results and comparisons | [`summary.py`](qwen_baseline/summary.py) writes per-run results. [`final_report.py`](qwen_baseline/final_report.py) compares the final runs. |
| Tests | [`tests/`](qwen_baseline/tests/) includes comparisons with the [original implementations](qwen_baseline/legacy/). |

Each classification run saves its settings, answers, metrics, and report under `qwen_baseline/results/<run>/`. The images and generated classification results stay out of Git.

## Code leak experiments

Start with the [code leak README](qwen_baseline/leak_exploration/README.md). The [experiment files](qwen_baseline/leak_exploration/) and [earlier pilots](qwen_baseline/leak_exploration/pilots/) are in the same folder.
