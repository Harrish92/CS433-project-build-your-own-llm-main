#!/bin/bash
# RL experiment on Kuma: the fixed RL stage (scripts/chat_rl.py), started from the packaged model in submission/.
# We only choose how many math and code tokens to train on. The package is only read: everything is written to
# $RL_DIR (in the home directory: /scratch on Kuma cannot create new files) and results/final_rl_<run>.json.
#
#   bash jobs/kuma_rl.sh prepare        # once, on the login node (needs internet): build the fixed RL problems
#   sbatch jobs/kuma_rl.sh small        # 10M math + 10M code tokens: about 0.7% of the budget
#   sbatch jobs/kuma_rl.sh large        # 30M math + 30M code tokens: about 2.1% of the budget (3.3% is left)
#SBATCH --job-name=kuma-rl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
RUN="${1:-}"
case "$RUN" in
    prepare) ;;
    small) MATH=1e7; CODE=1e7 ;;
    large) MATH=3e7; CODE=3e7 ;;
    test)  MATH=1;   CODE=1 ;;          # one step of each, to check that it runs
    *) echo "usage: kuma_rl.sh prepare|small|large|test"; exit 1 ;;
esac
PACKAGE="${PACKAGE:-$PWD/submission}"
RL_DIR="${RL_DIR:-$HOME/nc_rl}"
export NANOCHAT_BASE_DIR="$RL_DIR" OMP_NUM_THREADS=1
source .venv/bin/activate

if [ "$RUN" = prepare ]; then
    # the packaged SFT model and tokenizer, as links: sft:final in $RL_DIR is the submitted model
    models=("$PACKAGE"/policy/model_*.pt)
    [ "${#models[@]}" -eq 1 ] && [ -f "${models[0]}" ] || { echo "expected one model in $PACKAGE/policy"; exit 1; }
    mkdir -p "$RL_DIR/chatsft_checkpoints/final"
    rm -f "$RL_DIR"/chatsft_checkpoints/final/*
    ln -s "$PACKAGE"/policy/model_*.pt "$PACKAGE"/policy/meta_*.json "$RL_DIR/chatsft_checkpoints/final/"
    ln -sfn "$PACKAGE/policy/tokenizer" "$RL_DIR/tokenizer"
    python -m scripts.prepare_data --rl --num-workers 4
    ls -lL "$RL_DIR/chatsft_checkpoints/final"
    echo "RL PREPARED"
    exit 0
fi

tag="final_rl_$RUN"
out="$RL_DIR/chatrl_checkpoints/$tag"
echo "host $(hostname) | commit $(git rev-parse --short HEAD) | $tag: $MATH math + $CODE code tokens | $(date)"
# evaluation loads the highest step in the output folder: move an earlier run of this tag aside
if [ -d "$out" ]; then mv "$out" "$out.old-$(date +%Y%m%d-%H%M%S)"; fi
rm -f "results/$tag.json"
python -u -m scripts.chat_rl --model-tag final --output-tag "$tag" --math-tokens "$MATH" --code-tokens "$CODE" \
    --save-every 1000000   # only the final checkpoint: RL cannot resume from an intermediate one
echo "RL done: $(date)"
python -m scripts.evaluate --model "rl:$tag" --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl" ${EVAL_ARGS:-}
[ "$RUN" = test ] || python -m analysis.compare_runs "$tag:final"
echo "RL RUN FINISHED: $(date)"
