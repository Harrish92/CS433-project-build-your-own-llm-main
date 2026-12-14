#!/bin/bash
# SFT experiments on Kuma: fine-tune the same pretrained model on different SFT mixtures, then evaluate each one.
# All runs share one job (one wait in the queue); a run takes a few minutes. Needs the sources of configs/data/sft.json.
#
#   sbatch jobs/kuma_sft.sh                      # all runs, from the abl_raw checkpoint
#   sbatch jobs/kuma_sft.sh base tinygsm         # a subset
#   BASE=abl_both sbatch jobs/kuma_sft.sh        # from another pretrained model
#   BASE=final SUFFIX=_r2 sbatch jobs/kuma_sft.sh x2 meta1   # a second run of the same recipes (SFT varies between runs)
# The log ends with a table of all runs.
# The pretrained checkpoint is only read: outputs go to sft:<BASE>_sft_<run><SUFFIX> and results/<BASE>_sft_<run><SUFFIX>.json.
#SBATCH --job-name=kuma-sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=cs-433
#SBATCH --partition=l40s

set -uo pipefail          # no -e: a failed run must not stop the next ones
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
BASE="${BASE:-abl_raw}"
SUFFIX="${SUFFIX:-}"      # e.g. SUFFIX=_r2: a repeat of the same runs, with its own outputs
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1
mkdir -p logs results
source .venv/bin/activate || exit 1

declare -A MIX=(
    [base]="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"                           # control: the baseline's SFT, repeated
    [nochat]="gsm8k:4,mbpp:8,tinygsm:1"                                    # without general chat
    [tinygsm]="gsm8k:4,mbpp:8,tinygsm_200k:1,smoltalk:1"                   # more Python math
    [meta]="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa_100k:0.5"       # more word problems
    [magic]="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder_short:1"        # more Python problems
    # round 2: more TinyGSM was the clear winner of round 1
    [long]="gsm8k:8,mbpp:16,tinygsm:2,smoltalk:2"                          # control: about as many steps as [tinygsm], baseline data
    [tiny_nochat]="gsm8k:4,mbpp:8,tinygsm_200k:1"                          # [tinygsm] without general chat
    [tiny_meta]="gsm8k:4,mbpp:8,tinygsm_200k:1,smoltalk:1,metamathqa_100k:0.5"
    [tiny_meta_nochat]="gsm8k:4,mbpp:8,tinygsm_200k:1,metamathqa_100k:0.5"
    [tiny_x2]="gsm8k:4,mbpp:8,tinygsm_200k:2,smoltalk:1"                   # even more TinyGSM
    # round 3, on the final checkpoint: spend the budget left (about 390 SFT steps fit; tiny_meta_nochat uses 129)
    [x2]="gsm8k:8,mbpp:16,tinygsm_200k:2,metamathqa_100k:1"                # tiny_meta_nochat, everything twice
    [meta1]="gsm8k:4,mbpp:8,tinygsm_200k:1,metamathqa_100k:1"              # tiny_meta_nochat, twice the MetaMathQA
)
[ $# -gt 0 ] || set -- base nochat tinygsm meta magic
for run in "$@"; do
    [ -n "${MIX[$run]:-}" ] || { echo "unknown run '$run' (have: ${!MIX[*]})"; exit 1; }
done
for run in "$@"; do
    tag="${BASE}_sft_${run}${SUFFIX}"
    echo "=== $tag: ${MIX[$run]} | $(date)"
    rm -f "results/$tag.json"
    # evaluation loads the highest step in the output folder: move an earlier run of this tag aside
    out="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
    [ -d "$out" ] && mv "$out" "$out.old-$(date +%Y%m%d-%H%M%S)"
    python -m scripts.chat_sft --model-tag="$BASE" --output-tag="$tag" --mixture="${MIX[$run]}" \
        --device-batch-size=32 --val-every=-1 \
    && python -m scripts.evaluate --model "sft:$tag" --output "results/$tag.json" --save-outputs "results/${tag}_outputs.jsonl" \
    || echo "=== $tag FAILED"
done

python - "$BASE" "$SUFFIX" "$@" <<'PY'
import json, os, sys
base, suffix, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
subsets = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]
print(f"\n{'run':<30s}" + "".join(f"{s.split('/')[1]:>13s}" for s in subsets) + f"{'score':>9s}")
for tag in [base] + [f"{base}_sft_{r}{suffix}" for r in runs]:
    path = f"results/{tag}.json"
    if not os.path.exists(path):
        print(f"{tag:<30s}  no result"); continue
    s = json.load(open(path))["summary"]
    print(f"{tag:<30s}" + "".join(f"{100 * s['subsets'][k]['accuracy']:13.1f}" for k in subsets) + f"{100 * s['final_score']:9.2f}")
PY
