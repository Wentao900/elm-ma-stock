"""
Module: src/memory/embedding_index.py

Tiny in-memory vector index over the memory-bank events (V2, spec §16.2).
We deliberately do NOT depend on `faiss` (compilation pain on Windows for V2);
brute-force numpy dot-product is fast enough up to ~100k events.

Embeddings are assumed to be L2-normalised by `EventEmbedder`, so cosine
similarity reduces to a dot product.

Reference: numpy (BSD-3) only; no source copied from any vector-search project.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class EmbeddingIndexHit:
    idx: int
    score: float


class EmbeddingIndex:
    """Flat brute-force cosine index over (n, d) L2-normalised vectors."""

    def __init__(self, vectors: np.ndarray):
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got {vectors.shape}")
        self.vectors = vectors.astype(np.float32, copy=False)
        self.n, self.dim = self.vectors.shape

    def search(self, query: np.ndarray, top_k: int = 10,
               allow_mask: np.ndarray | None = None) -> List[EmbeddingIndexHit]:
        """Return the top-k most similar rows.

        `allow_mask`: optional boolean (n,) array; rows where mask is False are
        excluded (used by `retrieve_similar_cases` to drop future events).
        """
        if self.n == 0:
            return []
        q = query.astype(np.float32, copy=False).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query dim {q.shape[0]} != index dim {self.dim}")
        sims = self.vectors @ q                # (n,)
        if allow_mask is not None:
            sims = np.where(allow_mask, sims, -np.inf)
        k = min(top_k, self.n)
        # argpartition is faster than full sort for k << n
        if k < self.n:
            part = np.argpartition(-sims, kth=k - 1)[:k]
            part = part[np.argsort(-sims[part])]
        else:
            part = np.argsort(-sims)
        return [EmbeddingIndexHit(idx=int(i), score=float(sims[i])) for i in part
                if np.isfinite(sims[i])]
