#!/bin/bash
#SBATCH --job-name=leak-matrix
#SBATCH --account=pi_ag245
#SBATCH --partition=gpu_h200,gpu_b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=logs/leak-matrix-%A_%a.out
#SBATCH --error=logs/leak-matrix-%A_%a.err
# Lab-copy launcher for the pixel crossover matrix (32B PGD peaks 72.1 GiB, so
# this needs the >= 96 GB GPU pools; 8 h limit sized for a few images x eps per
# shard). Same environment plumbing as run_text_lab.sbatch: private venv,
# offline hf_cache with a snapshot preflight, imagenette2.tgz extracted per job
# (the assembled dev split lives only inside the tgz).
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$(pwd -P)" = /nfs/roberts/project/pi_ag245/mae73/CPSC4710/qwen_baseline
folder="$1"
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
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"

python=.venv/bin/python
if [[ -f .course-venv/ready ]]; then python=.course-venv/bin/python; fi

# The private cache must already hold the pinned snapshot; fail fast with a
# clear message instead of an offline-mode traceback.
read -r model revision < <("$python" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["model"], p["revision"])' "$folder/plan.json")
snapshot="$HF_HUB_CACHE/models--${model//\//--}/snapshots/$revision"
test -f "$snapshot/config.json" || { echo "Missing model snapshot: $snapshot — download it into ../hf_cache first (see lab/download_32b.sbatch)"; exit 1; }

test -f ../imagenette_eda/data/imagenette2.tgz || { echo "Missing ../imagenette_eda/data/imagenette2.tgz"; exit 1; }
work=$(mktemp -d "${TMPDIR:-/tmp}/leak-matrix-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/data"
tar -xzf ../imagenette_eda/data/imagenette2.tgz -C "$work/data" imagenette2/train

exec "$python" -u leak_exploration/run_matrix.py --data "$work/data/imagenette2" --out "$folder" --shard "$SLURM_ARRAY_TASK_ID" "${@:2}"
