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

    def __init__(self, vectors: np.ndarray, device: str = "cpu"):
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got {vectors.shape}")
        self.vectors = vectors.astype(np.float32, copy=False)
        self.n, self.dim = self.vectors.shape
        self.device = "cpu"
        self._torch = None
        self._vectors_t = None
        if device != "cpu":
            self._init_torch(device)

    def _init_torch(self, device: str) -> None:
        try:
            import torch
        except Exception:
            return
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            return
        if device == "cpu":
            return
        self._torch = torch
        self.device = device
        self._vectors_t = torch.as_tensor(self.vectors, dtype=torch.float32, device=device)

    def _search_torch(self, query: np.ndarray, top_k: int,
                      allow_mask: np.ndarray | None = None) -> List[EmbeddingIndexHit]:
        torch = self._torch
        q = torch.as_tensor(query.astype(np.float32, copy=False).reshape(-1), device=self.device)
        sims = self._vectors_t @ q
        if allow_mask is not None:
            mask = torch.as_tensor(allow_mask.astype(bool, copy=False), device=self.device)
            sims = sims.masked_fill(~mask, float("-inf"))
        k = min(top_k, self.n)
        vals, idx = torch.topk(sims, k=k, largest=True, sorted=True)
        vals_np = vals.detach().cpu().numpy()
        idx_np = idx.detach().cpu().numpy()
        return [EmbeddingIndexHit(idx=int(i), score=float(v)) for i, v in zip(idx_np, vals_np)
                if np.isfinite(v)]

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
        if self._vectors_t is not None:
            return self._search_torch(q, top_k=top_k, allow_mask=allow_mask)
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
