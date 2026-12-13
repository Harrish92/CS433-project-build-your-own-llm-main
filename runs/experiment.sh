#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. Rebuilds our submitted model from scratch:
#
#   data (filtered math and code, web)  ->  tokenizer (fixed)  ->  pretraining d12  ->  SFT  ->  evaluation  ->  package
#
# Same model, optimizer and training code as the baseline: only the data and the training length change.
#
#   bash runs/experiment.sh                   # 1 GPU (about 7.5 h on an L40S, plus the data)
#   NPROC=4 bash runs/experiment.sh           # 4 GPUs on one node, same FLOPs
#
# Optional, for our own runs (a rebuild from scratch needs none of them):
#   SKIP_SETUP=1   the environment, data and tokenizer are already in $NANOCHAT_BASE_DIR
#   RESUME=1       continue an interrupted pretraining from its last saved checkpoint (same recipe and TAG only)
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
# The recipe. The defaults below are the submitted model (the environment can override them, for quick tests only).
DEPTH="${DEPTH:-12}"
# 1 step = 512 x 1024 tokens = 0.0135% of the budget B: 7394 steps fit in B, SFT included
NUM_ITERATIONS="${NUM_ITERATIONS:-7000}"
MIXTURE="${MIXTURE:-fineweb:0.20,finemath_grade_school_xl:0.60,code_max20k_dedup:0.20}"
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm_200k:1,metamathqa_100k:0.5}"
# the sources used above, by data config
PRETRAIN_SOURCES="fineweb,finemath_grade_school_xl,code_max20k_dedup"      # configs/data/ours.json
SFT_SOURCES="gsm8k,mbpp"                                                   # configs/data/ours.json
SFT_EXTRA_SOURCES="tinygsm_200k,metamathqa_100k"                           # configs/data/sft.json

# -----------------------------------------------------------------------------
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-final}"
OUT="${OUT:-submission}"
SKIP_SETUP="${SKIP_SETUP:-}"
RESUME="${RESUME:-}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
mkdir -p "$NANOCHAT_BASE_DIR" results

if [ -z "$SKIP_SETUP" ]; then
    # Python environment (uv)
    command -v uv &> /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
fi
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_SETUP" ]; then
    # Data, with the standard pipeline (selection filters, dedup, decontamination, manifests). Filters: my_filters.py
    python -m scripts.prepare_data --config configs/data/ours.json --only "$PRETRAIN_SOURCES,$SFT_SOURCES"
    python -m scripts.prepare_data --config configs/data/sft.json --only "$SFT_EXTRA_SOURCES"
    # Tokenizer: the fixed one, the same for every team
    python -m scripts.tok_train
fi

# -----------------------------------------------------------------------------
# Pretraining (C_pretrain): the baseline's d12, on our mixture and for longer
RESUME_ARGS=""
STEP=0
if [ -n "$RESUME" ]; then
    # the last step whose model, metadata and optimizer state were all saved
    for meta in "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"/meta_*.json; do
        s="${meta##*/meta_}"; s="${s%.json}"
        [ -f "${meta%/*}/model_$s.pt" ] && [ -f "${meta%/*}/optim_${s}_rank0.pt" ] && STEP=$((10#$s))
    done
    [ "$STEP" -gt 0 ] || { echo "RESUME=1 but no checkpoint of '$TAG' to resume from"; exit 1; }
    RESUME_ARGS="--resume-from-step=$STEP"
    echo "resuming '$TAG' from step $STEP"
fi
if [ "$STEP" -lt "$NUM_ITERATIONS" ]; then
    $LAUNCH scripts.base_train $SEP \
        --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
        --mixture="$MIXTURE" --num-iterations="$NUM_ITERATIONS" \
        --device-batch-size=32 --save-every="$SAVE_EVERY" --model-tag="$TAG" $RESUME_ARGS
fi
echo "pretraining done: $(date)"

# -----------------------------------------------------------------------------
# SFT (C_SFT): the baseline's, with ~10x more TinyGSM (word problems solved by a Python function),
# 50k MetaMathQA word problems, and without the general chat data (smoltalk)
# Evaluation and packaging load the HIGHEST step in the SFT folder, so an older SFT run of this TAG with more steps
# would be picked instead of this one: move any earlier SFT checkpoints of this TAG aside first.
SFT_DIR="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
if [ -d "$SFT_DIR" ]; then mv "$SFT_DIR" "$SFT_DIR.old-$(date +%Y%m%d-%H%M%S)"; echo "moved the earlier SFT checkpoints of '$TAG' aside"; fi
$LAUNCH scripts.chat_sft $SEP --model-tag="$TAG" --mixture="$SFT_MIXTURE" \
    --device-batch-size=32 --val-every=-1
echo "SFT done: $(date)"

# -----------------------------------------------------------------------------
# Evaluation on the validation suite, and the submission package
$LAUNCH scripts.evaluate $SEP --model "sft:$TAG" --output "results/$TAG.json" --save-outputs "results/${TAG}_outputs.jsonl"
python -m scripts.make_submission --model "sft:$TAG" --runner runs/experiment.sh --out "$OUT"
echo "all done: $(date)"
