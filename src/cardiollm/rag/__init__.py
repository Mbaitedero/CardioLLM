"""Retrieval augmented generation: index the knowledge base and search it.

    text_preprocessing.py  TP1/TP4 pipeline (tokens, stopwords, lemmas, medical abbreviations)
    bm25.py                Okapi BM25 sparse ranking (refinement of TP2's TF-IDF)
    dense.py               contextual sentence embeddings (TP3's BERT step, retrieval-trained models)
    fusion.py              hybrid ranking: reciprocal rank fusion or weighted sum
    indexer.py             builds models/rag_index/ from data/knowledge_base/
    retriever.py           searches it at answer time

Which representation works best was measured in notebooks/04_text_representations_retrieval.ipynb.
"""

from .bm25 import BM25
from .indexer import build_index, load_chunks, split_text
from .retriever import Retriever
from .text_preprocessing import preprocess

__all__ = ["BM25", "Retriever", "build_index", "load_chunks", "preprocess", "split_text"]
