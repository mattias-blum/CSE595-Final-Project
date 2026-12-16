#!/bin/bash
#SBATCH --job-name=halloc_evaluate
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/evaluate_%j.out
#SBATCH --error=logs/evaluate_%j.err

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

nvidia-smi

python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

python -u evaluate.py --device cuda "$@"

echo "Finished: $(date)"
