"""Retrieval: preprocessing, BM25, fusion, and the full index/search cycle with a fake encoder."""

import hashlib
import math

import numpy as np
import pytest

from cardiollm.config import settings
from cardiollm.rag import BM25, Retriever, build_index, preprocess
from cardiollm.rag import fusion


class HashEncoder:
    """Deterministic bag-of-words embedding so tests need no model download."""

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for t in preprocess(text, remove_stop=True, lemmatize=False):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % 64] += 1
        return v / (np.linalg.norm(v) + 1e-9)

    def encode_docs(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


@pytest.fixture
def tmp_settings(tmp_path):
    """Point the index to a temporary folder (settings is a frozen dataclass)."""
    old = {k: getattr(settings, k) for k in ("rag_index_dir", "retriever_mode", "hybrid_method")}
    object.__setattr__(settings, "rag_index_dir", tmp_path / "rag_index")
    yield settings
    for k, v in old.items():
        object.__setattr__(settings, k, v)


def test_preprocess_expands_abbreviations_and_keeps_negations():
    toks = preprocess("My BP is high and I do NOT have AFib or ischaemia", lemmatize=False)
    assert toks[:2] == ["blood", "pressure"]
    assert "not" in toks and "atrial" in toks and "fibrillation" in toks and "ischemia" in toks
    assert "my" not in toks and "is" not in toks


def test_bm25_matches_the_formula():
    docs = [["heart", "heart", "attack"], ["blood", "pressure"], ["heart", "rate"]]
    bm = BM25(k1=1.5, b=0.75).fit(docs)
    n, df, avgdl = 3, 2, 7 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    s = bm.scores(["heart"])
    assert s[0] == pytest.approx(expected, rel=1e-5) and s[1] == 0 and s[0] > s[2] > 0
    assert bm.scores(["unknownword"]).sum() == 0


def test_fusion():
    dense = np.array([0.9, 0.0, 0.8, 0.1])
    sparse = np.array([0.0, 3.0, 2.9, 1.0])
    assert np.argmax(fusion.rrf([dense, sparse])) == 2  # good in both lists wins
    assert np.argmax(fusion.weighted(dense, sparse, alpha=1.0)) == 0
    assert np.argmax(fusion.weighted(dense, sparse, alpha=0.0)) == 1


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_index_and_search_every_mode(tmp_settings, mode):
    meta = build_index(encoder=HashEncoder())
    assert meta["n_chunks"] > 0 and (tmp_settings.rag_index_dir / "dense.npy").exists()
    r = Retriever(mode=mode, encoder=HashEncoder())
    hits = r.search("What is AFib and does it raise stroke risk?")
    assert r.ready and len(hits) == settings.rag_top_k
    assert hits[0]["title"] == "Atrial fibrillation (AFib)"


def test_missing_index_disables_retrieval(tmp_settings):
    r = Retriever(mode="bm25")
    assert not r.ready and r.search("anything") == []
