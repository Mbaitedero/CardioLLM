"""Dense (contextual) sentence embeddings with sentence-transformers.

Some retrieval models expect an instruction prefix: bge-*-v1.5 wants
"Represent this sentence for searching relevant passages: " before short queries,
e5 models want "query: " / "passage: ". Using the wrong prefix measurably hurts results,
so prefixes are part of the configuration (see notebook 04 for the measured effect).
"""

from __future__ import annotations

import numpy as np


class DenseEncoder:
    def __init__(self, model_name: str, query_prefix: str = "", doc_prefix: str = "", max_seq_length: int = 256, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length

    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.doc_prefix + t for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]
