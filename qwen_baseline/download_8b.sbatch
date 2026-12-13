#!/bin/bash
#SBATCH --job-name=qwen-download-8b
#SBATCH --account=cpsc4710
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/download-8b-%j.out
#SBATCH --error=logs/download-8b-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/../hf_cache"
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Reuse the existing uv environment, unpacked on the compute node.
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen-download-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/env"
tar -xzf env.tar.gz -C "$work/env"
"$work/env/bin/python" -u - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

path = snapshot_download(
    "Qwen/Qwen3-VL-8B-Instruct",
    revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    max_workers=4,
)
Path("model-snapshot-8b.txt").write_text(path + "\n")
print("Model downloaded:", path)
PY
