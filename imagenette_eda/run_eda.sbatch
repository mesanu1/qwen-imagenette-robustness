#!/bin/bash
#SBATCH --job-name=imagenette-eda
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/eda-%j.out
#SBATCH --error=logs/eda-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load Python/3.12.3-GCCcore-13.3.0
PROJECT_DIR="$PWD"
TASK_WORK=$(mktemp -d "${TMPDIR:-/tmp}/imagenette-eda-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf "$TASK_WORK"' EXIT
mkdir -p "$TASK_WORK/env"
tar -xzf "$PROJECT_DIR/.tools/eda-env.tar.gz" -C "$TASK_WORK/env"
export IMAGENETTE_WORKDIR="$TASK_WORK"
export IMAGENETTE_ARCHIVE_DIR="$PROJECT_DIR/data"
export MPLCONFIGDIR="$TASK_WORK/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
"$TASK_WORK/env/bin/python" download.py
"$TASK_WORK/env/bin/python" eda.py
"$TASK_WORK/env/bin/python" make_report.py
mkdir -p "$PROJECT_DIR/outputs"
cp -r "$TASK_WORK/outputs/." "$PROJECT_DIR/outputs/"
cp "$TASK_WORK/data/provenance.json" "$PROJECT_DIR/data/provenance.json"
