# Qwen image robustness on Imagenette

Can small changes to an image lead Qwen3-VL to misclassify it even when the attacker doesn't know the exact classification prompt?

All classification attacks are in [`attacks.py`](qwen_baseline/attacks.py). The [experiment files](qwen_baseline/experiments/) pick functions from that file and set parameters such as the prompt, number of steps, and maximum pixel change. [`runner.py`](qwen_baseline/runner.py) calls them on each image and records Qwen's answers.

## Reproducing the results

### What this repository contains

Source, frozen experiment definitions and frozen prompt strings are tracked.
Imagenette images, model weights and run artifacts (`qwen_baseline/results/`)
are deliberately untracked, so a fresh clone holds everything needed to *launch*
a run but none of the outputs of past ones. The one exception is
[`RESULTS.md`](qwen_baseline/leak_exploration/RESULTS.md), which records the
code-leak numbers, the run history and the per-arm analysis in full.

### Environment

Python 3.12 and [uv](https://github.com/astral-sh/uv).
[`requirements.txt`](qwen_baseline/requirements.txt) pins the five direct
dependencies; [`requirements-lock.txt`](qwen_baseline/requirements-lock.txt) is
the fully frozen environment from the machine that produced the reported
results.

```bash
cd qwen_baseline && uv venv --python 3.12 && uv pip install -r requirements.txt
```

On Bouchet, [`setup.sbatch`](qwen_baseline/setup.sbatch) does this as a Slurm
job instead: it loads `Python/3.12.3-GCCcore-13.3.0`, builds the environment on
local scratch rather than on shared storage, and points `HF_HOME` at
`../hf_cache`.

```bash
cd qwen_baseline && sbatch setup.sbatch
```

The model snapshots are pre-downloaded by
[`download_32b.sbatch`](qwen_baseline/download_32b.sbatch) and
[`download_8b.sbatch`](qwen_baseline/download_8b.sbatch); the leak runs then
execute with `HF_HUB_OFFLINE=1`.

### Tests

Offline, no GPU and no model download:

```bash
cd qwen_baseline && uv run python -m unittest discover -s tests
cd qwen_baseline && uv run python -m unittest discover -s leak_exploration
```

The second suite enforces byte-identity of the guard and injection strings
against the frozen pilot artifacts in
[`anchors/`](qwen_baseline/leak_exploration/anchors/), so an accidental edit to
a prompt fails the build rather than silently changing an experiment.

### Which command produces which result

| Result | Command | Run folder |
| --- | --- | --- |
| Classification study: clean and random-noise controls, prompt access, method comparison, CroPA ablation, paired bootstrap intervals | `python3 submit.py final --submit` | `results/final-<timestamp>/` |
| Code leak, text-injection baseline (5 guards x 10 injections) | `python3 leak_exploration/submit_text.py --submit` | `results/leak-text5x10-32B-<timestamp>/` |
| Code leak, image attacks: per-method transfer matrices and per-method totals | `python3 leak_exploration/submit_gray.py --submit` | `results/leak-gray-32B-<timestamp>/` |
| G5 no-prohibition control, text battery | `python3 leak_exploration/submit_text_ablate.py --submit` | `results/leak-textG5-32B-<timestamp>/` |
| G5 no-prohibition control, image attacks | `python3 leak_exploration/submit_gray_ablate.py --submit` | `results/leak-grayG5-32B-<timestamp>/` |

Every submitter previews when `--submit` is omitted: it resolves the plan,
prints it and exits without queueing anything. That is the fastest way to read
an experiment's exact settings.

```bash
cd qwen_baseline && uv run python submit.py final
```

`submit.py` accepts the name of any file in
[`experiments/`](qwen_baseline/experiments/); `final` is the reported study,
which runs A0-A7 over the same 180 validation images in 12 shards of 15 images,
one H200 per shard, at most four concurrent. `--pilot` runs one example with at
most three updates per case.

Each run freezes a `plan.json`, a `config.json` of provenance hashes, and a copy
of the source files it executed into `results/<run>/code/`, so any run can be
repeated from the snapshot it recorded rather than from the current state of
this repository.

### Rebuilding a report from an existing run

Classification runs. This regenerates the per-example CSV, `report.md` and the
paired bootstrap table in `paired.csv` from the stored records, and needs no GPU:

```bash
cd qwen_baseline && uv run python summary.py results/<run>/
```

### Monitoring and resuming

```bash
cd qwen_baseline && uv run python -B progress.py <job-id> --watch        # classification
cd qwen_baseline && uv run python leak_exploration/progress.py --watch   # code leak
```

A shard that is requeued skips images whose records are already complete.
Failed shards of an existing gray run can be resumed against its frozen plan:

```bash
sbatch --array=<ids> leak_exploration/run_gray_lab.sbatch <run-dir> --resume
```

### Pinned versions and seeds

Model revisions are resolved from
[`qwen.json`](qwen_baseline/manifests/qwen.json):

| Model | Revision |
| --- | --- |
| Qwen3-VL-4B-Instruct | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Qwen3-VL-8B-Instruct | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Qwen3-VL-32B-Instruct | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` |

PyTorch is seeded with `20261115`. Question draws use base seed 0 plus the
first eight hexadecimal digits of the SHA-256 of the relative image path. The
paired bootstrap uses 10,000 resamples stratified by source class with seed
`4710`. The 32B leak runs load in `torch.bfloat16` with `attn_implementation="sdpa"`,
in eval mode with all weights frozen, and decode greedily under a 32-token cap.

### Compute

Reported on NVIDIA H200 (148 GiB), one GPU per task, `--mem=192G`,
`--time=08:00:00`, Slurm arrays throttled to four concurrent tasks. The gray
suite needs roughly 15 GPU-hours (about 5.5 hours wall clock at that
throttle); the text battery about 15 GPU-minutes.

### A note on `attacks.py` and the frozen strings

[`attacks.py`](qwen_baseline/attacks.py) is the shared attack library and is
imported, never edited; the leak experiments depend on that. The guards in
`guards.py`, the injections in `injections.py` and the image list in
`manifest.csv` are byte-frozen for the same reason. New ideas get new keys
rather than edits to existing ones.

[`submit_matrix.py`](qwen_baseline/leak_exploration/submit_matrix.py) is a
superseded dataset-photo crossover experiment, kept for reference. It produces
none of the reported results.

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
