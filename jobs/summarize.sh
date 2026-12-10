#!/bin/bash
# One line per finished training job: held-out SFT loss (lower is better; comparable between runs of the same depth and
# SFT mixture) and validation-suite score.   bash jobs/summarize.sh [logs/*.out]
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- logs/abl-*.out logs/mix_*.out
printf "%-42s %10s %8s\n" "log" "SFT bpb" "score"
for f in "$@"; do
    [ -f "$f" ] || continue
    # only what follows pretraining: its own val bpb is measured on the run's mixture and is not comparable
    bpb=$(sed -n '/^pretraining done/,$p' "$f" | grep -oP 'Minimum validation bpb: \K[0-9.]+' | tail -1)
    score=$(grep -oP 'FINAL SCORE:\s*\K[0-9.]+' "$f" | tail -1)
    printf "%-42s %10s %8s\n" "$(basename "$f" .out)" "${bpb:--}" "${score:--}"
done | sort -k2,2
