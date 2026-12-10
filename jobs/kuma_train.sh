#!/bin/bash
# =============================================================================
# One training run on Kuma (SCITAS, GPU): pretraining -> SFT -> evaluation on the validation suite.
# The data and the tokenizer must already be built (jobs/jed_data.sh) in the same $NANOCHAT_BASE_DIR.
#
#   sbatch --export=ALL,TAG=abl_raw,MIXTURE=configs/mixtures/abl_raw.json jobs/kuma_train.sh
#   sbatch --gres=gpu:4 --cpus-per-task=32 --mem=128G --export=ALL,TAG=...,MIXTURE=... jobs/kuma_train.sh     # more GPUs: same FLOPs, faster
#
# Variables (pass with --export):
#   TAG            run name: checkpoints base/sft:<TAG>, results in results/<TAG>.json       (required)
#   MIXTURE        pretraining mixture, a json file or "source:weight,..."                    (required)
#                  (--export splits on commas: for an inline mixture use  TAG=.. MIXTURE=.. sbatch --export=ALL ..)
#   NUM_ITERATIONS pretraining steps of 512 x 1024 tokens; 2520 = baseline compute (12 tokens/param, 34% of B)
#   DEPTH          model depth (12 = the baseline's d12)
#   SFT_MIXTURE    SFT mixture (default: the baseline's, fixed across the pretraining ablations)
# =============================================================================
#SBATCH --job-name=kuma-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8          # l40s: up to 8 cores per GPU
#SBATCH --mem=32G                  # training streams the data from disk; Kuma limits the memory per core
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s           # the h100 partition denies our QOS (academic)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${TAG:?set TAG, e.g. --export=ALL,TAG=abl_raw,MIXTURE=configs/mixtures/abl_raw.json}"
: "${MIXTURE:?set MIXTURE}"
NUM_ITERATIONS="${NUM_ITERATIONS:-2520}"
DEPTH="${DEPTH:-12}"
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
mkdir -p logs results
source .venv/bin/activate

NPROC="${SLURM_GPUS_ON_NODE:-1}"
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "host $(hostname) | GPUs $NPROC | TAG $TAG | MIXTURE $MIXTURE | steps $NUM_ITERATIONS | depth $DEPTH | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. pretraining (C_pretrain)
$LAUNCH scripts.base_train $SEP --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIXTURE" --num-iterations="$NUM_ITERATIONS" \
    --device-batch-size=32 --model-tag="$TAG"
echo "pretraining done: $(date)"

# 2. SFT (C_SFT), same number of GPUs as pretraining (it warm-starts the optimizer)
$LAUNCH scripts.chat_sft $SEP --model-tag="$TAG" --mixture="$SFT_MIXTURE" \
    --device-batch-size=32 --val-every=0 --save-every=25
echo "SFT done: $(date)"

# 3. evaluation on the full validation suite (official solver)
$LAUNCH scripts.evaluate $SEP --model "sft:$TAG" --output "results/$TAG.json" --save-outputs "results/${TAG}_outputs.jsonl"
echo "all done: $(date)"
