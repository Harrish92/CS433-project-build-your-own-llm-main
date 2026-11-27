"""
Filters for the data config (configs/data/ours.json).
"""
import hashlib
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
