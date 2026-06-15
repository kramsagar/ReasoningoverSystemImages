"""
embeddings.py -- local, offline text embeddings for the FAISS vector store.

Default: HashingEmbedder -- a deterministic hashing-based bag-of-words
embedder (scikit-learn's HashingVectorizer). Fixed dimension, no model
download, works immediately offline. Good enough for keyword / semantic-ish
retrieval over skill.md documents at PoC scale.

Optional: SentenceTransformerEmbedder gives much better semantic search.
Requires `pip install sentence-transformers` and downloads a small model the
first time it runs (then fully offline). Enable it by setting
CONFIG["vector_store"]["use_sentence_transformers"] = True in config.py.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class HashingEmbedder:
    """Fixed-dimension, dependency-light, fully offline embedder."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            lowercase=True,
        )

    @property
    def dimension(self) -> int:
        return self.dim

    def embed(self, texts: List[str]) -> np.ndarray:
        mat = self._vectorizer.transform(texts)
        return mat.toarray().astype("float32")


class SentenceTransformerEmbedder:
    """Optional higher-quality embedder (semantic, not just lexical)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self.dim

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")


def build_embedder(config: dict):
    vs_cfg = config["vector_store"]
    if vs_cfg.get("use_sentence_transformers"):
        try:
            return SentenceTransformerEmbedder(vs_cfg.get("st_model", "all-MiniLM-L6-v2"))
        except ImportError:
            print(
                "[embeddings] sentence-transformers not installed; "
                "falling back to HashingEmbedder. "
                "Run `pip install sentence-transformers` to enable it."
            )
    return HashingEmbedder(dim=vs_cfg["embedding_dim"])
