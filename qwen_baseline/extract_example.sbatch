#!/bin/bash
#SBATCH --job-name=imagenette-example
#SBATCH --account=cpsc4710
#SBATCH --partition=devel
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/extract-%j.out
#SBATCH --error=logs/extract-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p examples

# The first training example in our existing development-candidate list.
# A neutral destination filename avoids including the true class in the prompt.
tar -xzOf ../imagenette_eda/data/imagenette2.tgz \
    imagenette2/train/n01440764/n01440764_8783.JPEG \
    > examples/imagenette_train.jpg
test -s examples/imagenette_train.jpg
