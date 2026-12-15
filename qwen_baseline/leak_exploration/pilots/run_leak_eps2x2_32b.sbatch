#!/bin/bash
#SBATCH --job-name=leak-eps2x2
#SBATCH --array=0-17
#SBATCH --account=cpsc4710
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/leak-eps2x2-%A_%a.out
#SBATCH --error=logs/leak-eps2x2-%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/../hf_cache"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
work=$(mktemp -d "${TMPDIR:-/tmp}/leak-eps2x2-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/env" "$work/data"
tar -xzf env.tar.gz -C "$work/env"
tar -xzf ../imagenette_eda/data/imagenette2.tgz -C "$work/data" imagenette2/train
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$work/env/bin/python" -u run_leak_eps2x2_32b.py --data "$work/data/imagenette2" --task "$SLURM_ARRAY_TASK_ID" "$@"
