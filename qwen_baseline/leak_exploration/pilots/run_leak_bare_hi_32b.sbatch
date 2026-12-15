#!/bin/bash
#SBATCH --job-name=leak-bare-hi-32b
#SBATCH --account=cpsc4710
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/leak-bare-hi-32b-%j.out
#SBATCH --error=logs/leak-bare-hi-32b-%j.err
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
work=$(mktemp -d "${TMPDIR:-/tmp}/leak-bare-hi-32b-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/env" "$work/data"
tar -xzf env.tar.gz -C "$work/env"
tar -xzf ../imagenette_eda/data/imagenette2.tgz -C "$work/data" imagenette2/train
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$work/env/bin/python" -u run_leak_bare_hi_32b.py --data "$work/data/imagenette2" "$@"
