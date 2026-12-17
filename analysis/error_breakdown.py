"""
Error analysis of evaluated runs, from results/<run>_outputs.jsonl: arithmetic by problem type, why code answers fail,
and how many answers run on to about the 512-token limit. The programs run in the sandbox of nanochat/execution.py.

python -m analysis.error_breakdown                                  # the runs of the report
python -m analysis.error_breakdown abl_web final_sft_meta1
"""
import json
import re
import sys
from collections import Counter

from nanochat.execution import execute_code
from tasks.eval_suite import build_program, extract_program, load_suite

REPORT_RUNS = ["abl_web", "abl_raw", "abl_raw_sft_base", "abl_raw_sft_nochat", "final_sft_meta1", "final", "final_rl_small", "final_rl_large"]
LONG_ANSWER = 500   # tokens, prompt included


def python_math_failure(code):
    result = execute_code(code + "\nprint(repr(float(solution())))", timeout=10)
    return "runs, wrong number" if result.success else "crashes"


def mbpp_failure(code, item):
    if not re.search(r"def\s+" + re.escape(item["entry_point"]) + r"\b", code):
        return "wrong function name"
    result = execute_code(build_program(item, code, item["test"]), timeout=20)
    return "runs, wrong result" if "Assert" in (result.error or "") + (result.stderr or "") else "crashes"


def code_failures(records, subset, items):
    reasons = Counter()
    for r in records:
        if r["subset"] != subset or r["correct"]:
            continue
        code = extract_program(r["output"])
        try:
            compile(code, "answer", "exec")
        except (SyntaxError, ValueError):
            reasons["does not parse"] += 1
            continue
        reasons[python_math_failure(code) if subset == "python_math" else mbpp_failure(code, items[r["id"]])] += 1
    return dict(reasons)


if __name__ == "__main__":
    items = {item["id"]: item for item in load_suite("data/val")}
    for run in sys.argv[1:] or REPORT_RUNS:
        with open(f"results/{run}_outputs.jsonl", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        print(f"== {run}")
        solved, total = Counter(), Counter()
        for r in records:
            if r["subset"] == "arithmetic":     # ids like arithmetic/2da-17: 2 digits, a(ddition) s(ubtraction) m(ultiplication)
                digits = r["id"].split("/")[1][0] + "-digit"
                total[digits] += 1
                solved[digits] += r["correct"]
        print("  arithmetic solved: " + ", ".join(f"{d} {solved[d]}/{total[d]}" for d in sorted(total)))
        for subset in ("python_math", "mbpp_easy"):
            print(f"  {subset} failures: {code_failures(records, subset, items)}")
        long_answers = Counter(r["subset"] for r in records if r["tokens"] >= LONG_ANSWER)
        print(f"  answers of {LONG_ANSWER}+ tokens: {dict(long_answers)}")
