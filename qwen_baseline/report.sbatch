#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 "$1/code/summary.py" "$1"
