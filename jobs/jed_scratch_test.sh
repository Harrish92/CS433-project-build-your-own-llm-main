#!/bin/bash
# =============================================================================
# From-scratch test of the experiment runner (README section 9 checklist), on Jed (CPU only).
# Runs runs/experiment.sh exactly as the graders would (setup, data build, tokenizer, pretraining, SFT, evaluation,
# packaging) on a FRESH, empty base dir, but with a tiny model and a tiny SFT so that it runs on CPU.
# It checks that every step runs end to end without manual steps; the score of the tiny model means nothing.
#
#   sbatch jobs/jed_scratch_test.sh        # from the repository root, after git pull
#   tail -f logs/jed-scratch-test-<jobid>.out
# Success: the log ends with "all done" and "SCRATCH TEST PASSED".
# =============================================================================
#SBATCH --job-name=jed-scratch-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
FRESH="/scratch/$USER/nc_fresh_test"
OUT_DIR="/scratch/$USER/submission_scratch_test"
[ ! -e "$FRESH" ] || { echo "$FRESH already exists: remove it first, the test needs an empty base dir"; exit 1; }
echo "host $(hostname) | commit $(git rev-parse --short HEAD) | fresh base dir $FRESH | $(date)"

# the full recipe, except the model size and training lengths (runs/experiment.sh allows these overrides for tests)
NANOCHAT_BASE_DIR="$FRESH" NPROC=1 DEPTH=4 NUM_ITERATIONS=20 SAVE_EVERY=10 TAG=scratchtest OUT="$OUT_DIR" \
SFT_MIXTURE="gsm8k:0.02,mbpp:0.2,tinygsm_200k:0.0005,metamathqa_100k:0.001" \
    bash runs/experiment.sh

# the package must be complete
for f in submission.json data_card.json data_manifest.json experiment.sh; do
    [ -f "$OUT_DIR/$f" ] || { echo "missing $OUT_DIR/$f"; exit 1; }
done
ls "$OUT_DIR"/policy/model_*.pt > /dev/null
diff -q "$OUT_DIR/experiment.sh" runs/experiment.sh
.venv/bin/python -c "import json, sys; p = json.load(open(sys.argv[1]))['problems']; print('data problems:', p); sys.exit(1 if p else 0)" \
    "$OUT_DIR/data_manifest.json"
echo "SCRATCH TEST PASSED: $(date)"
