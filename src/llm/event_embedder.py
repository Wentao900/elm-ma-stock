"""
Module: src/llm/event_embedder.py

Event-text embedder (V2, spec §16.2).

Two backends are supported:

1. **TF-IDF** (default, no heavy deps) — `sklearn.feature_extraction.text.TfidfVectorizer`.
   Reference: scikit-learn/scikit-learn (BSD-3), standard public API.
   Adaptation: we lowercase + Chinese-character-aware char-ngrams (n=2..4) so
   it works on both English headlines and Chinese 财经新闻 without a tokenizer.

2. **SentenceTransformer** (optional) — `UKPLab/sentence-transformers` (Apache-2.0).
   Default model id: `paraphrase-multilingual-MiniLM-L12-v2` (~118MB, multilingual).
   We do NOT vendor or modify the library; only the public `.encode()` API is used.
   When sentence-transformers is not installed, we transparently fall back to TF-IDF.

The embedder always normalises vectors to unit L2 norm so that downstream
cosine similarity reduces to a dot product.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class EmbedderConfig:
    backend: str = "tfidf"           # "tfidf" | "sentence_transformer"
    st_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    tfidf_ngram_min: int = 2
    tfidf_ngram_max: int = 4
    tfidf_max_features: int = 5000
    tfidf_analyzer: str = "char_wb"   # works for both en + zh without a tokenizer
    batch_size: int = 64
    device: str = "cpu"


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    return (mat / norms).astype(np.float32, copy=False)


class EventEmbedder:
    """Unified embedder; auto-fallback from sentence_transformer to tfidf."""

    def __init__(self, config: Optional[EmbedderConfig] = None):
        self.config = config or EmbedderConfig()
        self._tfidf = None
        self._st = None
        self._dim: Optional[int] = None

    # ---------- TF-IDF backend ----------
    def _fit_tfidf(self, texts: Sequence[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        self._tfidf = TfidfVectorizer(
            analyzer=self.config.tfidf_analyzer,
            ngram_range=(self.config.tfidf_ngram_min, self.config.tfidf_ngram_max),
            max_features=self.config.tfidf_max_features,
            lowercase=True,
        )
        self._tfidf.fit(list(texts) or [""])
        self._dim = len(self._tfidf.get_feature_names_out())

    def _tfidf_encode(self, texts: Sequence[str]) -> np.ndarray:
        assert self._tfidf is not None
        mat = self._tfidf.transform(list(texts)).astype(np.float32).toarray()
        return _normalise(mat)

    # ---------- sentence-transformers backend ----------
    def _load_st(self) -> bool:
        if self._st is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            return False
        try:
            self._st = SentenceTransformer(self.config.st_model_name, device=self.config.device)
            self._dim = int(self._st.get_sentence_embedding_dimension())
            return True
        except Exception:
            self._st = None
            return False

    def _st_encode(self, texts: Sequence[str]) -> np.ndarray:
        assert self._st is not None
        emb = self._st.encode(list(texts), batch_size=self.config.batch_size,
                              show_progress_bar=False, convert_to_numpy=True,
                              normalize_embeddings=True)
        return emb.astype(np.float32, copy=False)

    # ---------- public ----------
    def fit(self, texts: Sequence[str]) -> "EventEmbedder":
        """For TF-IDF, fit the vocabulary; sentence-transformer needs no fitting."""
        if self.config.backend == "sentence_transformer" and self._load_st():
            return self
        # default / fallback path
        self.config.backend = "tfidf"
        self._fit_tfidf(texts)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self.config.backend == "sentence_transformer" and self._st is not None:
            return self._st_encode(texts)
        if self._tfidf is None:
            self.fit(texts)
        return self._tfidf_encode(texts)

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("call fit() / encode() before reading .dim")
        return int(self._dim)

    @property
    def backend(self) -> str:
        return "sentence_transformer" if self._st is not None else "tfidf"

    # ---------- persistence (TF-IDF only — ST is loaded from HF cache) ----------
    def save(self, path: str) -> None:
        import joblib
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "config": self.config.__dict__,
            "tfidf": self._tfidf,
            "dim": self._dim,
        }, p)

    @classmethod
    def load(cls, path: str) -> "EventEmbedder":
        import joblib
        obj = joblib.load(path)
        cfg = EmbedderConfig(**obj["config"])
        m = cls(cfg)
        m._tfidf = obj["tfidf"]
        m._dim = obj["dim"]
        return m
