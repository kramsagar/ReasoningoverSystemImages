"""
vector_store.py -- local FAISS-backed vector store for skill.md documents.

This is the "memory" component from the design:

    extractor -> skill.md -> chunk -> embed -> FAISS index (on disk)

Everything is stored on disk under data/vector_db/ (index.faiss + meta.json).
No external services.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import faiss
import numpy as np

from embeddings import build_embedder


def _chunk_text(text: str, chunk_words: int, overlap_words: int) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_words - overlap_words, 1)
    for i in range(0, len(words), step):
        chunk = words[i : i + chunk_words]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if i + chunk_words >= len(words):
            break
    return chunks


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


class FaissVectorStore:
    """A small, persistent, FAISS IndexFlatIP (cosine similarity) store.

    `meta` is a parallel list of dicts; meta[i] describes the chunk whose
    embedding is row i of the FAISS index.
    """

    def __init__(self, config: dict):
        self.config = config
        self.embedder = build_embedder(config)
        self.dim = self.embedder.dimension

        self.index_path = config["paths"]["vector_index"]
        self.meta_path = config["paths"]["vector_meta"]

        vs_cfg = config["vector_store"]
        self.chunk_words = vs_cfg["chunk_words"]
        self.overlap_words = vs_cfg["overlap_words"]

        self.index = faiss.IndexFlatIP(self.dim)
        self.meta: List[dict] = []

        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)

    # -- mutation --------------------------------------------------------------

    def add_document(self, doc_id: str, text: str, metadata: Optional[dict] = None) -> int:
        """Chunk + embed + index a skill.md document. Re-running with the
        same doc_id replaces its previous chunks. Returns #chunks stored."""
        metadata = metadata or {}
        self._remove_doc(doc_id)

        chunks = _chunk_text(text, self.chunk_words, self.overlap_words)
        if not chunks:
            return 0

        vectors = _normalize(self.embedder.embed(chunks))
        self.index.add(vectors)

        for i, chunk in enumerate(chunks):
            self.meta.append({**metadata, "doc_id": doc_id, "chunk_index": i, "text": chunk})

        self.save()
        return len(chunks)

    def _remove_doc(self, doc_id: str) -> None:
        """IndexFlatIP has no per-id delete, so on re-ingest we rebuild the
        index without this doc_id's vectors. Fine at PoC scale."""
        if not any(m["doc_id"] == doc_id for m in self.meta):
            return

        keep_meta = [m for m in self.meta if m["doc_id"] != doc_id]
        new_index = faiss.IndexFlatIP(self.dim)
        if keep_meta:
            texts = [m["text"] for m in keep_meta]
            vectors = _normalize(self.embedder.embed(texts))
            new_index.add(vectors)

        self.index = new_index
        self.meta = keep_meta

    # -- query -------------------------------------------------------------------

    def query(self, text: str, top_k: int = 5) -> List[dict]:
        if self.index.ntotal == 0:
            return []
        vec = _normalize(self.embedder.embed([text]))
        scores, idxs = self.index.search(vec, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            entry = dict(self.meta[idx])
            entry["score"] = float(score)
            results.append(entry)
        return results

    def count(self) -> int:
        return self.index.ntotal
