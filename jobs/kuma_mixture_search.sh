#!/bin/bash
# Mixture search on Kuma: how much web / math / code to pretrain on. Run it after the ablations have settled which
# version of each source to use. Same model, compute and SFT in every run; only the mixture weights change.
#
#   bash jobs/kuma_mixture_search.sh                         # all candidates on d8 (~6x cheaper than d12)
#   bash jobs/kuma_mixture_search.sh mathheavy lowweb        # a subset
#   DEPTH=12 bash jobs/kuma_mixture_search.sh mathheavy      # confirm the best ones on d12 (baseline compute)
#   MATH=finemath CODE=codeparrot bash jobs/kuma_mixture_search.sh      # other versions of the sources
# Then: bash jobs/summarize.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
WEB="${WEB:-fineweb}"
MATH="${MATH:-finemath_grade_school}"
CODE="${CODE:-code_max20k_dedup}"
export DEPTH="${DEPTH:-8}"
case "$DEPTH" in            # 12 tokens per scaling parameter, as the baseline
    8)  export NUM_ITERATIONS=1920; TIME=04:00:00 ;;   # x 256 x 1024 tokens (auto batch size)
    12) export NUM_ITERATIONS=2520; TIME=08:00:00 ;;   # x 512 x 1024 tokens
    *)  echo "DEPTH must be 8 or 12"; exit 1 ;;
esac

declare -A WEIGHTS=(        # web math code
    [balanced]="0.33 0.33 0.34"
    [current]="0.30 0.45 0.25"
    [mathheavy]="0.20 0.60 0.20"
    [codeheavy]="0.20 0.40 0.40"
    [lowweb]="0.10 0.50 0.40"
)
[ $# -gt 0 ] || set -- balanced current mathheavy codeheavy lowweb
for name in "$@"; do
    [ -n "${WEIGHTS[$name]:-}" ] || { echo "unknown mixture '$name' (have: ${!WEIGHTS[*]})"; exit 1; }
done
for name in "$@"; do
    read -r w m c <<< "${WEIGHTS[$name]}"
    export TAG="mix_d${DEPTH}_${name}" MIXTURE="$WEB:$w,$MATH:$m,$CODE:$c"
    echo "$TAG: $MIXTURE"
    # through the environment, not --export=VAR=...: sbatch splits that list on commas
    sbatch ${SBATCH_OPTS:-} --time="$TIME" --job-name="$TAG" --export=ALL jobs/kuma_train.sh
done
