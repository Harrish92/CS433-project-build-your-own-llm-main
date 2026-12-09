#!/bin/bash
# =============================================================================
# Data job for Jed (SCITAS, CPU only). Builds our data, trains the tokenizer and profiles FineWeb.
# Training then runs on Kuma (GPU), which sees the same /scratch.
#
#   sbatch jobs/jed_data.sh            # from the repository root
#   squeue -u $USER                    # status
#   tail -f logs/jed-data-<jobid>.out  # progress
# =============================================================================
#SBATCH --job-name=jed-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your course account>   # remove one '#' if your jobs need an account

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"   # the repository root you ran sbatch from
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR" logs
source .venv/bin/activate
echo "host $(hostname) | base dir $NANOCHAT_BASE_DIR | $(date)"

# 1. FineWeb (4 shards, required unchanged) and the fixed tokenizer: every training run needs them
python -m scripts.prepare_data --config configs/data/ours.json --only fineweb --num-workers "$SLURM_CPUS_PER_TASK"
python -m scripts.tok_train
echo "tokenizer done: $(date)"

# 2. Profile FineWeb shard 0 (read-only) for our filter decisions
python -m analysis.profile_fineweb > logs/fineweb_profile.txt 2>&1 || echo "profiling failed: see logs/fineweb_profile.txt"

# 3. The rest of our data config (CodeParrot and FineMath sources; already-built sources are skipped)
python -m scripts.prepare_data --config configs/data/ours.json --num-workers "$SLURM_CPUS_PER_TASK"
echo "all done: $(date)"
