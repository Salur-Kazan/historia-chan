"""Deterministic local text embeddings for memory retrieval.

No model download and no network access: words and character n-grams
of the text are hashed into a fixed-size vector (signed feature
hashing) and L2-normalised. Texts that share words / substrings end up
with similar vectors, which is enough to rank the stored memories for
a short query.

Swap this module for a neural embedder later without touching the
store or the extractor: keep the same
``embed_text(text) -> list[float]`` contract and the same dimension.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

#: Dimension of every stored memory vector.
EMBEDDING_DIM = 512

_WORD_RE = re.compile(r"[a-z0-9']+")


def _stable_hash(token: str) -> int:
    """Stable 64-bit hash (Python's built-in ``hash()`` is salted
    per process and must NOT be used for stored features)."""
    return int.from_bytes(
        hashlib.md5(token.encode("utf-8")).digest()[:8],
        "big",
    )


def _features(text: str) -> list[str]:
    """Split a text into weighted hashable features.

    Whole words (prefix ``w:``) plus character 3/4-grams of longer
    words (prefix ``n:``) so that different word forms still partially
    match (""likes"" vs ""like"", ""playing"" vs ""play"").
    """
    words = _WORD_RE.findall(text.lower())
    features: list[str] = [f"w:{word}" for word in words]
    for word in words:
        if len(word) < 4:
            continue
        for n in (3, 4):
            for i in range(len(word) - n + 1):
                features.append(f"n:{word[i:i + n]}")
    return features


def embed_text(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Embed one text into a fixed-size, L2-normalised float vector.

    The vector is deterministic: the same text always produces the
    same vector, on every run and on every machine.
    """
    vec = np.zeros(dim, dtype=np.float32)

    if not text or not text.strip():
        return vec.tolist()

    for feature in _features(text):
        h = _stable_hash(feature)
        index = h % dim
        sign = 1.0 if (h >> 63) & 1 else -1.0
        weight = 2.0 if feature.startswith("w:") else 1.0
        vec[index] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm

    return vec.tolist()
