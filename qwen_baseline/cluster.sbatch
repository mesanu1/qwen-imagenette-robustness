#!/bin/bash
#SBATCH --account=cpsc4710
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HOME="$PWD/../hf_cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
work=$(mktemp -d "${TMPDIR:-/tmp}/imagenette-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/env" "$work/data"
tar -xzf env.tar.gz -C "$work/env"
tar -xzf ../imagenette_eda/data/imagenette2.tgz -C "$work/data"
"$work/env/bin/python" -u "$1/code/runner.py" "$1" "$work/data/imagenette2" "$SLURM_ARRAY_TASK_ID"
