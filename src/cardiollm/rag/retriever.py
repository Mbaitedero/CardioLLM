"""Search the knowledge base built by `cardiollm.rag.indexer`.

Three modes (RETRIEVER_MODE in .env), compared in notebook 04:
    bm25    sparse lexical search (TP1 preprocessing + BM25)
    dense   contextual sentence embeddings + cosine similarity (selected by notebook 04)
    hybrid  both, fused with RRF or a weighted sum

The index is small (hundreds to a few thousand chunks), so search is a brute-force
matrix product in NumPy: a few milliseconds, no vector database needed. For a corpus
of millions of chunks, swap in FAISS or a vector database (see docs/ARCHITECTURE.md).
"""

from __future__ import annotations

import json
import logging

import numpy as np

from ..config import settings
from . import fusion
from .text_preprocessing import preprocess

log = logging.getLogger(__name__)
MODES = {"bm25", "dense", "hybrid"}


MAX_CHUNKS_PER_DOC = 2  # default passages kept from one document (RAG_MAX_CHUNKS_PER_DOC in .env)


class Retriever:
    """If the index has not been built yet, the retriever stays disabled and returns
    no passages, so the rest of the assistant still works (without citations)."""

    def __init__(self, top_k: int | None = None, mode: str | None = None, encoder=None,
                 max_chunks_per_doc: int | None = None):
        self.top_k = settings.rag_top_k if top_k is None else top_k
        self.max_chunks = max(1, settings.rag_max_chunks_per_doc if max_chunks_per_doc is None else max_chunks_per_doc)
        self.mode = (mode or settings.retriever_mode).lower()
        if self.mode not in MODES:
            raise ValueError(f"RETRIEVER_MODE must be one of {sorted(MODES)}, got '{self.mode}'")
        self.chunks: list[dict] = []
        self.encoder = encoder
        self.dense = self.bm25 = None
        try:
            self._load()
        except FileNotFoundError:
            log.warning("RAG disabled: no index in %s. Run: python -m cardiollm.rag.indexer", settings.rag_index_dir)
        except Exception as exc:
            log.warning("RAG disabled (%s)", exc)
            self.chunks = []

    def _load(self) -> None:
        import joblib

        d = settings.rag_index_dir
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        if self.mode in {"bm25", "hybrid"}:
            self.bm25 = joblib.load(d / "bm25.joblib")
            if meta.get("text_options") != settings.text_options():
                log.warning("Index was built with other text options %s; rebuild it", meta.get("text_options"))
        if self.mode in {"dense", "hybrid"}:
            if meta.get("embedding_model") != settings.embedding_model:
                raise RuntimeError(
                    f"index built with {meta.get('embedding_model')} but EMBEDDING_MODEL={settings.embedding_model}; rebuild it"
                )
            self.dense = np.load(d / "dense.npy")
            if self.encoder is None:
                from .dense import DenseEncoder

                self.encoder = DenseEncoder(
                    settings.embedding_model,
                    settings.embedding_query_prefix,
                    settings.embedding_doc_prefix,
                    settings.embedding_max_seq_length,
                )

    @property
    def ready(self) -> bool:
        return bool(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        """Relevance score of every chunk for the query (higher is better)."""
        sparse_s = dense_s = None
        if self.bm25 is not None:
            sparse_s = self.bm25.scores(preprocess(query, **settings.text_options()))
        if self.dense is not None:
            dense_s = self.dense @ self.encoder.encode_query(query)
        if self.mode == "bm25":
            return sparse_s
        if self.mode == "dense":
            return dense_s
        if settings.hybrid_method == "weighted":
            return fusion.weighted(dense_s, sparse_s, settings.hybrid_alpha)
        return fusion.rrf([dense_s, sparse_s], k=settings.rrf_k)

    def search(self, query: str) -> list[dict]:
        """Return up to top_k documents: {text, title, source, url, score}.

        Passages that come from the same document are merged into one entry (in reading order,
        at most max_chunks_per_doc of them), so a document is cited once with one number."""
        if not self.ready or self.top_k <= 0 or not query.strip():
            return []
        s = self.scores(query)
        max_chunks = getattr(self, "max_chunks", MAX_CHUNKS_PER_DOC)
        groups: dict[str, dict] = {}
        for i in np.argsort(-s, kind="stable"):
            meta = self.chunks[i]["metadata"]
            key = meta.get("file") or meta.get("url") or meta.get("title", "")
            if key not in groups:
                if len(groups) >= self.top_k:
                    continue
                groups[key] = {"meta": meta, "score": float(s[i]), "chunks": []}
            g = groups[key]
            if len(g["chunks"]) < max_chunks:
                g["chunks"].append((meta.get("chunk", 0), self.chunks[i]["text"]))
            if len(groups) >= self.top_k and all(len(x["chunks"]) >= max_chunks for x in groups.values()):
                break
        return [
            {
                "text": "\n[...]\n".join(t for _, t in sorted(g["chunks"])),
                "title": g["meta"].get("title", ""),
                "source": g["meta"].get("source", ""),
                "url": g["meta"].get("url", ""),
                "score": round(g["score"], 4),
            }
            for g in groups.values()
        ]
