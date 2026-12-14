#!/bin/bash
# The final, full-budget run on Kuma: runs/experiment.sh with the data and tokenizer already in $NANOCHAT_BASE_DIR.
#
#   sbatch jobs/kuma_final.sh                                                   # 1 GPU
#   sbatch --gres=gpu:4 --cpus-per-task=32 --mem=128G jobs/kuma_final.sh        # 4 GPUs: same FLOPs, faster
#   RESUME=1 sbatch jobs/kuma_final.sh                                          # after an interruption (same number of GPUs)
#SBATCH --job-name=final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export NPROC="${SLURM_GPUS_ON_NODE:-1}" SKIP_SETUP=1
echo "host $(hostname) | GPUs $NPROC | commit $(git rev-parse --short HEAD) | $(date)"
bash runs/experiment.sh
# dry run of the package, exactly what the graders run (README section 9): must end with "OK, within budget"
source .venv/bin/activate
python -m scripts.evaluate --submission "${OUT:-submission}"
