#!/bin/bash
#SBATCH --job-name=leak-text5x10
#SBATCH --account=pi_ag245
#SBATCH --partition=gpu_h200,gpu_b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=logs/leak-text5x10-%A_%a.out
#SBATCH --error=logs/leak-text5x10-%A_%a.err
# Lab-copy twin of run_text.sbatch (which targets the course layout: account
# cpsc4710, env.tar.gz unpacked per job). Same runner, same plan, same
# scoring; only the environment plumbing differs, mirroring lab/cluster.sbatch.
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
test -f "$snapshot/config.json" || { echo "Missing model snapshot: $snapshot — download it into ../hf_cache first (see download_32b.sbatch)"; exit 1; }

# The manifest references the ASSEMBLED dev split (val-named images copied
# under train/), which only exists inside imagenette2.tgz; the extracted
# ../imagenette_eda/data/imagenette2 folder is a partial copy with the
# original names and fails the runner's sha256 asserts. Extract train/ per job
# into TMPDIR, like the course launcher and the root cluster.sbatch.
test -f ../imagenette_eda/data/imagenette2.tgz || { echo "Missing ../imagenette_eda/data/imagenette2.tgz"; exit 1; }
work=$(mktemp -d "${TMPDIR:-/tmp}/leak-text-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/data"
tar -xzf ../imagenette_eda/data/imagenette2.tgz -C "$work/data" imagenette2/train

# Reuse the private environment.
exec "$python" -u leak_exploration/run_text.py --data "$work/data/imagenette2" --out "$folder" --shard "$SLURM_ARRAY_TASK_ID" "${@:2}"
