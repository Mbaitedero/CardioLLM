"""Build the knowledge base index (BM25 + dense embeddings) from data/knowledge_base/.

Run from the project root (CPU is enough, no Colab needed):

    python -m cardiollm.rag.indexer

It rebuilds the whole index (models/rag_index/) every time, so just run it again
after adding or editing documents, or after changing a retrieval setting in .env.
Supported files: .md, .txt, .pdf

Markdown files may start with a small header block between two lines of three
dashes, holding `title:`, `source:` and `url:`. That metadata is shown to the
user as the citation for each answer.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from ..config import settings

log = logging.getLogger(__name__)

CHUNK_SIZE = 900  # characters, roughly 200 tokens
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Split an optional header block (title/source/url) from the body."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, flags=re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on paragraphs first, then pack paragraphs into chunks of about `size` chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if len(p) > size:  # very long paragraph: flush, then hard split it
            if current:
                chunks.append(current)
                current = ""
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap:]
        if len(current) + len(p) + 2 <= size:
            current = f"{current}\n\n{p}" if current else p
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail}\n\n{p}" if tail else p
    if current:
        chunks.append(current)
    return chunks


def read_document(path: Path) -> tuple[dict, str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        return {"title": path.stem.replace("_", " ")}, text
    return parse_front_matter(path.read_text(encoding="utf-8"))


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    files = sorted(p for p in kb_dir.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"} and p.name.lower() != "readme.md")
    for path in files:
        meta, body = read_document(path)
        base = {
            "title": meta.get("title", path.stem.replace("_", " ")),
            "source": meta.get("source", path.name),
            "url": meta.get("url", ""),
            "file": path.name,
        }
        for i, piece in enumerate(split_text(body)):
            chunks.append(Chunk(id=f"{path.stem}-{i}", text=piece, metadata={**base, "chunk": i}))
    return chunks


def index_text(chunk: Chunk) -> str:
    """Text that gets indexed: the document title helps both retrievers."""
    return f"{chunk.metadata['title']}. {chunk.text}"


def build_index(encoder=None) -> dict:
    """Build the sparse (BM25) and dense indexes and save them to settings.rag_index_dir.

    Both are always built, so switching RETRIEVER_MODE never requires a rebuild.
    `encoder` can be injected (tests); by default the configured sentence-transformer is loaded.
    """
    import joblib
    import numpy as np

    from .bm25 import BM25
    from .text_preprocessing import preprocess

    chunks = load_chunks(settings.kb_dir)
    if not chunks:
        raise SystemExit(f"No documents found in {settings.kb_dir}")
    texts = [index_text(c) for c in chunks]

    opts = settings.text_options()
    bm25 = BM25(k1=settings.bm25_k1, b=settings.bm25_b).fit([preprocess(t, **opts) for t in texts])

    if encoder is None:
        from .dense import DenseEncoder

        encoder = DenseEncoder(
            settings.embedding_model,
            settings.embedding_query_prefix,
            settings.embedding_doc_prefix,
            settings.embedding_max_seq_length,
        )
    dense = encoder.encode_docs(texts)

    out = settings.rag_index_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks.json").write_text(
        json.dumps([{"id": c.id, "text": c.text, "metadata": c.metadata} for c in chunks], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    np.save(out / "dense.npy", dense)
    joblib.dump(bm25, out / "bm25.joblib")
    meta = {
        "n_chunks": len(chunks),
        "embedding_model": settings.embedding_model,
        "embedding_doc_prefix": settings.embedding_doc_prefix,
        "embedding_dim": int(dense.shape[1]),
        "text_options": opts,
        "bm25": {"k1": settings.bm25_k1, "b": settings.bm25_b, "vocab_size": len(bm25.vocab)},
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    meta = build_index()
    print(f"Indexed {meta['n_chunks']} chunks from {settings.kb_dir} into {settings.rag_index_dir}")
    print(json.dumps(meta, indent=2))
