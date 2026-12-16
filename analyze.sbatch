#!/bin/bash
#SBATCH --job-name=halloc_analyze
#SBATCH --account=cse595f26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/analyze_%j.out
#SBATCH --error=logs/analyze_%j.err

set -eo pipefail

module load gcc/10.3.0
module load python/3.11.5

source "$HOME/halloc-venv/bin/activate"

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

python -u analyze.py "$@"

echo "Finished: $(date)"
