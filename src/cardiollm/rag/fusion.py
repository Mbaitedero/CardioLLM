"""Combine sparse (BM25) and dense rankings into one: hybrid retrieval.

Sparse retrieval is strong on exact medical terms ("bradycardia", drug names); dense
retrieval is strong on paraphrases ("my heart beats too slowly"). Fusing both usually
beats either one alone. Two standard methods:

* Reciprocal Rank Fusion (RRF): score = sum over rankings of 1 / (k + rank). It only
  uses ranks, so it needs no score normalisation and no tuning besides k (60 is standard).
* Weighted fusion: min-max normalise each score vector, then alpha * dense + (1 - alpha) * sparse.
  alpha is tuned on the dev queries in notebook 04.

IMPORTANT: also copied into notebooks/04_text_representations_retrieval.ipynb. Keep both identical.
"""

from __future__ import annotations

import numpy as np


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of each document, 1 = best (ties broken by position)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def rrf(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    return sum(1.0 / (k + _ranks(s)) for s in score_lists)


def _minmax(s: np.ndarray) -> np.ndarray:
    lo, hi = float(s.min()), float(s.max())
    return np.zeros_like(s, dtype=np.float32) if hi - lo < 1e-12 else ((s - lo) / (hi - lo)).astype(np.float32)


def weighted(dense_scores: np.ndarray, sparse_scores: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    return alpha * _minmax(dense_scores) + (1.0 - alpha) * _minmax(sparse_scores)
