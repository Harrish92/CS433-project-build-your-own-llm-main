"""
Profile one raw FineWeb shard: size, lengths, metadata, quality signals, near-duplicates, sample pages.
Read-only: it looks at $NANOCHAT_BASE_DIR/raw (downloaded by prepare_data) and writes nothing.

    python -m analysis.profile_fineweb                # shard 0
    python -m analysis.profile_fineweb --shard 1 --dedup-docs 200000
"""
import argparse
import collections
import glob
import os
import random
import re
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

from my_filters import NearDedup
from nanochat.common import get_base_dir

parser = argparse.ArgumentParser()
parser.add_argument("--shard", type=int, default=0)
parser.add_argument("--dedup-docs", type=int, default=200_000, help="near-dedup is measured on the first N docs")
parser.add_argument("--samples", type=int, default=4, help="sample pages shown per group")
args = parser.parse_args()

files = sorted(glob.glob(os.path.join(get_base_dir(), "raw", "HuggingFaceFW--fineweb", "sample-10BT", "train", "*.parquet")))
assert files, "no raw FineWeb shard: run prepare_data with the fineweb source first"
path = files[args.shard]
pf = pq.ParquetFile(path)
print(f"== {path}\nsize {os.path.getsize(path)/1e9:.2f} GB | rows {pf.metadata.num_rows:,} | columns {pf.schema_arrow.names}")
cols = ["text", "url", "language_score", "token_count"] + [c for c in ("dump",) if c in pf.schema_arrow.names]
rows = pq.read_table(path, columns=cols).to_pylist()
n = len(rows)

# --- size and the 1024-token crop of the dataloader (token_count is FineWeb's GPT-2 count, close to ours)
tok = np.array([r["token_count"] for r in rows], dtype=np.float64)
chars = np.array([len(r["text"]) for r in rows])
eff = np.minimum(tok, 1024)
print(f"\n== size\ntokens {tok.sum()/1e9:.2f}B (x15 shards ~{15*tok.sum()/1e9:.1f}B) | chars/token {chars.sum()/tok.sum():.2f}")
print("tokens per doc pct 10/25/50/75/90/99:", np.percentile(tok, [10, 25, 50, 75, 90, 99]).astype(int))
print(f"docs > 1024 tokens: {(tok > 1024).mean():.0%} | trained/counted (crop at 1024): {eff.sum()/tok.sum():.0%}")
for cap in [500, 2000, 5000, 1e9]:
    m = tok <= cap
    print(f"  max tokens {cap if cap < 1e9 else 'none':>6}: docs {m.mean():6.1%} | counted {tok[m].sum()/tok.sum():6.1%} | trained {eff[m].sum()/eff.sum():6.1%}")

# --- metadata
ls = np.array([r["language_score"] for r in rows])
print("\n== language_score (fastText English)\npct 1/10/25/50/75:", np.percentile(ls, [1, 10, 25, 50, 75]).round(3))
for th in [0.8, 0.85, 0.9, 0.95]:
    m = ls >= th
    print(f"  >= {th}: docs {m.mean():6.1%} | tokens {tok[m].sum()/tok.sum():6.1%}")
if "dump" in cols:
    print("crawl dumps:", len({r["dump"] for r in rows}), "| top:", collections.Counter(r["dump"] for r in rows).most_common(3))
dom = collections.Counter(urlparse(r["url"]).netloc for r in rows)
print(f"\n== domains: {len(dom):,} distinct | top 20 = {sum(c for _, c in dom.most_common(20))/n:.1%} of docs")
print("top 20:", [d for d, _ in dom.most_common(20)])
tld = collections.Counter(urlparse(r["url"]).netloc.rsplit(".", 1)[-1] for r in rows)
print("top TLDs:", tld.most_common(10))

# --- quality signals (Gopher / C4 style)
def signals(text):
    words = text.split()
    lines = [l for l in text.splitlines() if l.strip()]
    nw, nl = max(1, len(words)), max(1, len(lines))
    return dict(
        mean_word=sum(map(len, words)) / nw,
        alpha_words=sum(any(c.isalpha() for c in w) for w in words) / nw,
        bullet_lines=sum(l.lstrip().startswith(("•", "-", "*", "·")) for l in lines) / nl,
        ellipsis_lines=sum(l.rstrip().endswith(("...", "…")) for l in lines) / nl,
        short_lines=sum(len(l.split()) < 4 for l in lines) / nl,
        dup_lines=1 - len(set(lines)) / nl,
        boiler=len(re.findall(r"(?i)cookie|privacy policy|terms of (use|service)|all rights reserved|click here|subscribe|log ?in|sign up", text)) * 1000 / max(1, len(text)),
    )
S = [signals(r["text"]) for r in rows]
print("\n== quality signals: pct 50/90/99")
for k in S[0]:
    v = np.array([s[k] for s in S])
    print(f"  {k:15s} {np.percentile(v, [50, 90, 99]).round(3)}")

# --- relevance to the benchmarks (grade-school math, Python)
MATH = re.compile(r"(?i)\b(how many|how much|in all|altogether|total|dollars?|cents|percent|fractions?|add(ition)?|subtract(ion)?|multipl(y|ication)|divi(de|sion)|equation|calculat\w*|solve|math\w*)\b")
ARITH = re.compile(r"\b\d{1,4}\s*[\+\-\*×x÷/]\s*\d{1,4}\s*=\s*\d{1,6}\b")
CODE = re.compile(r"\bdef \w+\(|\bimport \w+|\bprint\(|\breturn\b|```")
mrate = np.array([len(MATH.findall(r["text"])) * 1000 / max(1, len(r["text"])) for r in rows])
print("\n== relevance")
print(f"  math words per 1K chars: pct 50/90/99 {np.percentile(mrate, [50, 90, 99]).round(2)} | docs >= 2/1K: {(mrate >= 2).mean():.1%}")
print(f"  docs with worked arithmetic 'a op b = c': {np.mean([bool(ARITH.search(r['text'])) for r in rows]):.1%}")
print(f"  docs with code markers: {np.mean([bool(CODE.search(r['text'])) for r in rows]):.1%}")

# --- near-duplicates (within this shard, first N docs)
m = min(n, args.dedup_docs)
nd = NearDedup(seed=1)
dups = [i for i in range(m) if not nd.is_new(rows[i]["text"])]
print(f"\n== near-duplicates (MinHash, 5-gram Jaccard ~>= 0.8) in the first {m:,} docs: {len(dups)/m:.1%}")
ddom = collections.Counter(urlparse(rows[i]["url"]).netloc for i in dups)
print("  domains with most near-dups:", ddom.most_common(8))

# --- samples
random.seed(0)
def show(title, idx):
    print(f"\n== samples: {title}")
    for i in idx[:args.samples]:
        r = rows[i]
        print(f"--- {r['url'][:100]} | lang {r['language_score']:.2f} | {r['token_count']} tok")
        print(r["text"][:500].replace("\n", " / "))
show("random", random.sample(range(n), args.samples))
show("lowest language_score", list(np.argsort(ls)[:args.samples]))
show("highest boilerplate", sorted(range(n), key=lambda i: -S[i]["boiler"])[:args.samples])
show("most math words", random.sample(list(np.where(mrate >= 2)[0]), min(args.samples, int((mrate >= 2).sum()))))
show("near-duplicates", random.sample(dups, min(args.samples, len(dups))))
