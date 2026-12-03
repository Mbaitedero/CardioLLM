"""Okapi BM25, the classic sparse ranking function used by search engines.

It refines TF-IDF (TP2) in two ways:
  * term frequency saturates (k1): the 10th "heart" in a document adds much less than the 1st;
  * long documents are penalised (b), so they do not win just by containing more words.

    score(q, d) = sum over query terms t of
                  idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

IMPORTANT: also copied into notebooks/04_text_representations_retrieval.ipynb. Keep both identical.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.weights = None  # (n_docs x vocab) sparse matrix of per-term BM25 contributions

    def fit(self, docs: list[list[str]]) -> "BM25":
        rows, cols, vals = [], [], []
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(tf)
        n_docs = len(docs)
        tf = sparse.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, len(self.vocab)))
        doc_len = np.asarray([len(d) for d in docs], dtype=np.float32)
        avgdl = float(doc_len.mean()) if n_docs else 1.0
        df = np.bincount(tf.indices, minlength=len(self.vocab)).astype(np.float32)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)  # always >= 0
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / max(avgdl, 1e-9))  # one value per document
        tf = tf.tocoo()
        w = self.idf[tf.col] * tf.data * (self.k1 + 1.0) / (tf.data + norm[tf.row])
        self.weights = sparse.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        """BM25 score of every document for one tokenised query, shape (n_docs,)."""
        counts = Counter(t for t in query if t in self.vocab)
        if not counts:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        ids = [self.vocab[t] for t in counts]
        qtf = np.asarray(list(counts.values()), dtype=np.float32)
        return np.asarray(self.weights[:, ids] @ qtf).ravel()
