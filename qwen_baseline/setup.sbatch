#!/bin/bash
#SBATCH --job-name=qwen-setup
#SBATCH --account=cpsc4710
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/setup-%j.out
#SBATCH --error=logs/setup-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/../hf_cache"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4
export UV_PYTHON_DOWNLOADS=never

# Build locally: installing thousands of package files on shared storage is slow.
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen-setup-XXXXXX")
trap 'rm -rf "$work"' EXIT
export UV_CACHE_DIR="$work/cache"
uv="$PWD/../imagenette_eda/.tools/uv/uv"
"$uv" venv --python "$(command -v python3)" "$work/env"
"$uv" pip install --python "$work/env/bin/python" -r requirements.txt
"$uv" pip freeze --python "$work/env/bin/python" > requirements-lock.txt
"$work/env/bin/python" -c 'from transformers import AutoProcessor, Qwen3VLForConditionalGeneration; print("Qwen imports OK", flush=True)'

# Keep one reusable environment archive; each GPU job unpacks it locally.
tar -C "$work/env" -czf env.tar.gz.new .
mv env.tar.gz.new env.tar.gz
"$work/env/bin/python" -u - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    "Qwen/Qwen3-VL-4B-Instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    max_workers=4,
)
print("Model downloaded:", path)
with open("model-snapshot.txt", "w") as f:
    f.write(path + "\n")
PY
