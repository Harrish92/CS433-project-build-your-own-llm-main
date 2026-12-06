"""
Filters for the data config (configs/data/ours.json).
"""
import hashlib
import re
import zlib

import numpy as np


class NearDedup:
    """
    MinHash + LSH near-duplicate detection. Keeps the first document of each group of near-duplicates.
    Similarity = Jaccard of the sets of word 5-grams. With 10 bands x 10 rows, a pair at similarity 0.8 is caught
    with probability ~0.89, at 0.7 ~0.25, at 0.6 ~0.06. Deterministic (crc32 shingles, seeded permutations).
    State lives in the instance: use one instance per source.
    """
    # Smallest prime above 2^32: the modulus must be smaller than a * x + b, or the "permutations" never wrap and are
    # all increasing in x (every permutation then picks the same shingle).
    PRIME = 4294967311

    def __init__(self, num_perm=100, bands=10, ngram=5, seed=0):
        assert num_perm % bands == 0
        self.bands, self.rows, self.ngram = bands, num_perm // bands, ngram
        rng = np.random.RandomState(seed)
        # x < 2^32 (crc32), a, b < 2^30: a * x + b < 2^63 (no int64 overflow)
        self.a = rng.randint(1, 1 << 30, size=num_perm, dtype=np.int64)
        self.b = rng.randint(0, 1 << 30, size=num_perm, dtype=np.int64)
        self.seen = set()

    def signature(self, text):
        words = text.split()
        n = self.ngram
        shingles = {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}
        x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in shingles), dtype=np.int64, count=len(shingles))
        return ((np.outer(x, self.a) + self.b) % self.PRIME).min(axis=0)

    def band_keys(self, sig):
        # stable 64-bit keys (Python's hash() of bytes changes between processes)
        r = self.rows
        return [int.from_bytes(hashlib.blake2b(bytes([i]) + sig[i * r:(i + 1) * r].tobytes(), digest_size=8).digest(),
                               "little") for i in range(self.bands)]

    def is_new(self, text):
        keys = self.band_keys(self.signature(text))
        if any(k in self.seen for k in keys):
            return False
        self.seen.update(keys)
        return True


# -----------------------------------------------------------------------------
# CodeParrot

CODE_MAX_CHARS = 20_000

def code_max_20k(document, record):
    """
    Drop Python files over 20K characters.
    """
    return len(document) <= CODE_MAX_CHARS


_CODE_DEDUP = NearDedup(seed=1)

def code_max_20k_dedup(document, record):
    """
    Drop Python files over 20K characters, then near-duplicates (forks and copies of the same file).
    """
    return len(document) <= CODE_MAX_CHARS and _CODE_DEDUP.is_new(document)


# -----------------------------------------------------------------------------
# FineMath: keep grade-school level math (the benchmarks are arithmetic and 1-2 step GSM8K problems)

_LATEX = re.compile(r"\$|\\(frac|int|sum|sqrt|lim|alpha|beta|theta|pi|cdot|left|right|begin|mathbb|partial|infty)\b|\^\{")
_ADVANCED = re.compile(r"(?i)\b(derivative|integral|integrat\w*|differentiat\w*|eigen\w*|matri(x|ces)|vector|theorem|lemma"
                       r"|proof|prove|limit|converge\w*|polynomial|logarithm\w*|trigonometr\w*|sin|cos|tan|calculus"
                       r"|complex number|series|topolog\w*|manifold|isomorph\w*|subspace|determinant|differential"
                       r"|hypothesis|variance|probability|physics|velocity|acceleration|momentum|electr\w*)\b")
_ELEMENTARY = re.compile(r"(?i)\b(how many|how much|in all|altogether|left over|each|total|apples?|cookies|marbles|candies"
                         r"|dollars?|cents|pencils?|books?|students|grade [1-6]|times as many|more than|fewer than"
                         r"|add(ition)?|subtract(ion)?|multipl(y|ication)|divi(de|sion)|sum of|difference|remainder"
                         r"|place value|fractions?)\b")
_ARITHMETIC = re.compile(r"\b\d{1,4}\s*[\+\-\*×x÷/]\s*\d{1,4}\s*=\s*\d{1,6}\b")   # a worked "12 + 7 = 19"

MATH_LEVEL_MIN = 0.0

def math_level_score(text):
    """
    Grade-school level score, in matches per 1K characters:
        elementary words + 2 * worked arithmetic - advanced words - LaTeX / 10.
    On FineMath shard 0: median 0; > 0 keeps 48% of pages (50% of trained tokens), e.g. nrich 78%, jiskha 53%,
    physicsforums 13%, math.stackexchange 4%, metamath 0%.
    """
    per_k = 1000 / max(1, len(text))
    return per_k * (len(_ELEMENTARY.findall(text)) + 2 * len(_ARITHMETIC.findall(text))
                    - len(_ADVANCED.findall(text)) - len(_LATEX.findall(text)) / 10)


def math_grade_school(document, record):
    """FineMath: keep pages with a grade-school level score > 0."""
    return math_level_score(document) > MATH_LEVEL_MIN
