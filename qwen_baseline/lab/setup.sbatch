#!/bin/bash
#SBATCH --job-name=imagenette-setup
#SBATCH --account=pi_ag245
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/setup-%j.out
#SBATCH --error=logs/setup-%j.err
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
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=180
export TMPDIR="$PWD/../tmp" HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$HF_HOME" ../imagenette_eda

# Prepare the dataset and environment once so each GPU task can start directly.
python3 -u ../imagenette_eda/download.py &
data_pid=$!
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python "$(command -v python3)" .venv
fi
uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -u - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

model = json.loads(Path("manifests/qwen.json").read_text())["models"]["4B"]
path = snapshot_download(model["model"], revision=model["revision"], max_workers=4,
                         allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
AutoProcessor.from_pretrained(path, local_files_only=True)
print("Qwen ready", path)
PY
wait "$data_pid"
echo '6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd  ../imagenette_eda/data/imagenette2.tgz' | sha256sum -c -
touch .venv/ready
echo "Setup complete"
