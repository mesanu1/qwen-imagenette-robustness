#!/bin/bash
#SBATCH --job-name=qwen-download-32b
#SBATCH --account=pi_ag245
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
# 37160755 was node-OOM-killed 20 s in on a1130u05n04 (streaming downloads
# need little RAM); retry with headroom and that node excluded.
#SBATCH --mem=32G
#SBATCH --exclude=a1130u05n04
#SBATCH --time=02:00:00
#SBATCH --output=logs/download-32b-%j.out
#SBATCH --error=logs/download-32b-%j.err
# Lab-copy twin of download_32b.sbatch (which targets the course layout:
# account cpsc4710, env.tar.gz unpacked per job). Downloads the same pinned
# 32B snapshot into the shared ../hf_cache layout using the private venv,
# mirroring lab/setup.sbatch environment plumbing.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$(pwd -P)" = /nfs/roberts/project/pi_ag245/mae73/CPSC4710/qwen_baseline
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/../cache" HF_HOME="$PWD/../hf_cache"
# The login environment can point Transformers at a different project's cache.
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
unset HUGGINGFACE_HUB_CACHE
export HF_HUB_CACHE="$HF_HOME/hub"
export TMPDIR="$PWD/../tmp" HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$TMPDIR" "$HF_HOME"

python=.venv/bin/python
if [[ -f .course-venv/ready ]]; then python=.course-venv/bin/python; fi

"$python" -u - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

path = snapshot_download(
    "Qwen/Qwen3-VL-32B-Instruct",
    revision="0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    max_workers=4,
)
Path("model-snapshot-32b.txt").write_text(path + "\n")
print("Model downloaded:", path)
PY
