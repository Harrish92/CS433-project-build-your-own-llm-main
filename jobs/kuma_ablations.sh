#!/bin/bash
# Submit the pretraining-data ablations on Kuma: same model (d12), compute (2520 steps) and SFT; only the data changes.
#   bash jobs/kuma_ablations.sh                # all four
#   bash jobs/kuma_ablations.sh raw code       # a subset
# Extra sbatch options, e.g. more GPUs per run:  SBATCH_OPTS="--gres=gpu:4 --cpus-per-task=32 --mem=128G" bash jobs/kuma_ablations.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
RUNS=("${@:-raw code math both}")
for run in ${RUNS[@]}; do
    mix="configs/mixtures/abl_${run}.json"
    [ -f "$mix" ] || { echo "no mixture $mix"; exit 1; }
    sbatch ${SBATCH_OPTS:-} --job-name="abl-$run" --export=ALL,TAG="abl_$run",MIXTURE="$mix" jobs/kuma_train.sh
done
