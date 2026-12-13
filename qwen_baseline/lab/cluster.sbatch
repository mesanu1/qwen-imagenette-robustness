#!/bin/bash
#SBATCH --account=pi_ag245
#SBATCH --partition=gpu_h200,gpu_b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$(pwd -P)" = /nfs/roberts/project/pi_ag245/mae73/CPSC4710/qwen_baseline
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/../cache" HF_HOME="$PWD/../hf_cache" HF_HUB_OFFLINE=1
export TMPDIR="$PWD/../tmp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
# The login environment can point Transformers at a different project's cache.
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
unset HUGGINGFACE_HUB_CACHE
export HF_HUB_CACHE="$HF_HOME/hub"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Reuse the private environment and verified originals without per-worker extraction.
python=.venv/bin/python
if [[ -f .course-venv/ready ]]; then python=.course-venv/bin/python; fi
data="$PWD/../imagenette_eda/data/imagenette2"
if [[ -d ../small_check ]] && grep -q '"dataset": "small_check"' "$1/plan.json"; then
    data="$PWD/../small_check"
fi
exec "$python" -u "$1/code/runner.py" "$1" "$data" "$SLURM_ARRAY_TASK_ID"
