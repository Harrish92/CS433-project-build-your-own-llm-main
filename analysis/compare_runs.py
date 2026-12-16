"""
Compare evaluated runs problem by problem, from results/<run>_outputs.jsonl (scripts/evaluate.py --save-outputs).

python -m analysis.compare_runs                                     # correct answers per subset and score of every run
python -m analysis.compare_runs final_sft_meta1                     # the score of one run with a 95% interval
python -m analysis.compare_runs abl_both:abl_raw                    # score difference A - B with a 95% interval
python -m analysis.compare_runs abl_both:abl_raw+abl_both_sft_base:abl_raw_sft_base     # averaged over several pairs

The interval is a paired bootstrap over the validation problems. It does not include the randomness of training.
"""
import glob
import json
import os
import re
import sys

import numpy as np

SUBSETS = ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]


def load_runs():
    subset_of = {}
    for family in ("math", "code"):
        with open(f"data/val/{family}_val.jsonl", encoding="utf-8") as f:
            for item in map(json.loads, f):
                subset_of[item["id"]] = item["subset"]
    ids = {s: sorted(i for i in subset_of if subset_of[i] == s) for s in SUBSETS}
    runs = {}
    for path in sorted(glob.glob("results/*_outputs.jsonl")):
        with open(path, encoding="utf-8") as f:
            correct = {r["id"]: r["correct"] for r in map(json.loads, f)}
        if all(i in correct for i in subset_of): # skip partial evaluations
            runs[os.path.basename(path)[:-len("_outputs.jsonl")]] = {s: np.array([correct[i] for i in ids[s]], float) for s in SUBSETS}
    return runs


def difference(runs, pairs, n=10000):
    rng = np.random.default_rng(0)
    total, per_subset = np.zeros(n), []
    for s in SUBSETS:
        d = np.mean([runs[a][s] - runs[b][s] for a, b in pairs], axis=0)
        per_subset.append(100 * d.mean())
        total += 100 * d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1) / len(SUBSETS)
    return per_subset, np.mean(per_subset), np.percentile(total, [2.5, 97.5])


def interval(run, n=10000):
    rng = np.random.default_rng(0)
    total = sum(100 * run[s][rng.integers(0, len(run[s]), (n, len(run[s])))].mean(axis=1) / len(SUBSETS) for s in SUBSETS)
    return np.percentile(total, [2.5, 97.5])


def exploration_flops():
    """Training FLOPs of all runs in results/: every pretrained model counted once, plus each run's own SFT or RL."""
    total, pretrained = 0, set()
    for path in glob.glob("results/*.json"):
        with open(path, encoding="utf-8") as f:
            budget = json.load(f)["budget"]
        base = re.split("_sft_|_rl_", os.path.basename(path)[:-len(".json")])[0]
        if base not in pretrained:
            pretrained.add(base)
            total += budget["pretrain_flops"]
        total += budget["rl_flops"] or budget["sft_flops"] # an RL run continues from an SFT run already counted
    return total


if __name__ == "__main__":
    runs = load_runs()
    if len(sys.argv) == 1:
        print(f"{'run':<34}" + "".join(f"{s:>13}" for s in SUBSETS) + f"{'score':>8}")
        for name, r in runs.items():
            print(f"{name:<34}" + "".join(f"{int(r[s].sum()):>13}" for s in SUBSETS) + f"{100 * np.mean([r[s].mean() for s in SUBSETS]):8.2f}")
        print(f"\ntraining compute of all these runs: {exploration_flops():.3e} FLOPs = {exploration_flops() / 3e18:.1f} x the budget")
    for spec in sys.argv[1:]:
        if ":" not in spec:
            low, high = interval(runs[spec])
            print(f"{spec}\n  score {100 * np.mean([runs[spec][s].mean() for s in SUBSETS]):.2f} [{low:.1f}, {high:.1f}]")
            continue
        per_subset, score, (low, high) = difference(runs, [p.split(":") for p in spec.split("+")])
        print(f"{spec}\n  score {score:+.2f} [{low:+.1f}, {high:+.1f}] | " + " ".join(f"{s} {d:+.1f}" for s, d in zip(SUBSETS, per_subset)))
