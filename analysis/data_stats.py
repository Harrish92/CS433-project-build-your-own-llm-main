"""
Statistics of our data sources that the report uses. Reads $NANOCHAT_BASE_DIR (default ~/.cache/nanochat), read-only.
Sources that are not built there are skipped. FineWeb has its own script (analysis/profile_fineweb.py).

python -m analysis.data_stats                       # everything
python -m analysis.data_stats code_max20k_dedup     # only these built sources, plus the raw files

1. Trainable share: the dataloader trains on at most 1,024 tokens per document (estimate: 3.5 characters per token).
2. CodeParrot: how much text the files over 20,000 characters hold, and the licences of the raw files.
3. Personal data: documents with an email address, or with text that looks like a private key or an AWS access key.
4. Math filter: share of pages kept per website, on the first raw FineMath shard, at a cutoff of 0.5.
5. The real share of each source in training: mixture weights count tokens before long documents are cut.
"""
import glob
import os
import re
import sys
from collections import Counter

import pyarrow.parquet as pq

from my_filters import CODE_MAX_CHARS, math_level_score
from nanochat.common import get_base_dir

CHARS_PER_TOKEN, MAX_TOKENS = 3.5, 1024
TRAINED_CHARS = int(CHARS_PER_TOKEN * MAX_TOKENS)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]@[A-Za-z0-9-]+\.[A-Za-z]{2,}")   # one character before the @ is enough to detect one
KEY = re.compile(r"AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |DSA )?PRIVATE KEY")
SOURCES = ["codeparrot", "code_max20k", "code_max20k_dedup", "finemath", "finemath_grade_school"]
COPYLEFT = ("gpl-2.0", "gpl-3.0", "agpl-3.0")
FINEWEB_TRAINABLE = 0.71   # measured by analysis/profile_fineweb.py (fineweb_profile.txt)
MIXTURES = {   # the d12 mixtures of the report: web, math, code
    "abl_raw": {"fineweb": 0.30, "finemath": 0.45, "codeparrot": 0.25},
    "abl_code": {"fineweb": 0.35, "finemath": 0.48, "code_max20k_dedup": 0.17},
    "abl_math": {"fineweb": 0.30, "finemath_grade_school": 0.45, "codeparrot": 0.25},
    "abl_both": {"fineweb": 0.35, "finemath_grade_school": 0.48, "code_max20k_dedup": 0.17},
    "final": {"fineweb": 0.20, "finemath_grade_school": 0.60, "code_max20k_dedup": 0.20},
}
SITES = ["nrich.maths.org", "math.stackexchange.com"]


def column(paths, name):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=[name]):
            yield from batch.column(0).to_pylist()


def source_stats(name, paths):
    docs = counted = trained = emails = emails_trained = keys = large = large_chars = 0
    for text in column(paths, "text"):
        n = len(text)
        docs, counted, trained = docs + 1, counted + n, trained + min(n, TRAINED_CHARS)
        if "@" in text:
            emails += bool(EMAIL.search(text))
            emails_trained += bool(EMAIL.search(text[:TRAINED_CHARS]))
        if "AKIA" in text or "PRIVATE KEY" in text:
            keys += bool(KEY.search(text))
        if n > CODE_MAX_CHARS:
            large, large_chars = large + 1, large_chars + n
    print(f"{name:<22} docs {docs:>9,} | trainable {trained / counted:4.0%} ({trained / CHARS_PER_TOKEN / 1e9:.2f}B tokens) | "
          f"email {emails / docs:5.1%}, in the trained part {emails_trained / docs:5.1%} | keys {keys} | "
          f"over {CODE_MAX_CHARS:,} chars: {large / docs:.0%} of docs, {large_chars / counted:.0%} of text")
    return trained / counted


if __name__ == "__main__":
    base, trainable = get_base_dir(), {"fineweb": FINEWEB_TRAINABLE}
    for name in sys.argv[1:] or SOURCES:
        paths = sorted(glob.glob(f"{base}/data/{name}/train/*.parquet"))
        if paths:
            trainable[name] = source_stats(name, paths)
    print()
    for mixture, weights in MIXTURES.items():
        if all(s in trainable for s in weights):
            real = {s: w * trainable[s] for s, w in weights.items()}
            print(f"real training shares of {mixture}: " + ", ".join(f"{s} {v / sum(real.values()):.0%}" for s, v in real.items()))

    raw = sorted(glob.glob(f"{base}/raw/codeparrot--codeparrot-clean/**/*.parquet", recursive=True))
    if raw:
        licences = Counter(column(raw, "license"))
        n = sum(licences.values())
        print(f"\nCodeParrot licences ({n:,} raw files): " + ", ".join(f"{k} {v / n:.1%}" for k, v in licences.most_common(8)))
        print(f"GPL or AGPL: {sum(licences[k] for k in COPYLEFT) / n:.1%}")

    raw = sorted(glob.glob(f"{base}/raw/HuggingFaceTB--finemath/**/*.parquet", recursive=True))[:1]
    if raw:
        kept, pages = Counter(), Counter()
        for text, url in zip(column(raw, "text"), column(raw, "url")):
            site = next((s for s in SITES if s in url), None)
            if site:
                pages[site] += 1
                kept[site] += math_level_score(text) > 0.5
        print("\nFineMath pages kept at a cutoff of 0.5: " + ", ".join(f"{s} {kept[s] / pages[s]:.0%} of {pages[s]}" for s in SITES if pages[s]))
