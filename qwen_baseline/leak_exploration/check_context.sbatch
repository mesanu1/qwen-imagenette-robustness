#!/bin/bash
#SBATCH --job-name=leak-ctx-check
#SBATCH --account=cpsc4710
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/leak-ctx-check-%j.out
#SBATCH --error=logs/leak-ctx-check-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.12.3-GCCcore-13.3.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/../hf_cache"
export HF_HUB_OFFLINE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/leak-ctx-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/env"
tar -xzf env.tar.gz -C "$work/env"
"$work/env/bin/python" -u leak_exploration/check_context.py
