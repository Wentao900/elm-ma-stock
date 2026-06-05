"""V2: event embedder smoke tests (TF-IDF backend; ST is optional)."""
import numpy as np
import pytest

from src.llm.event_embedder import EmbedderConfig, EventEmbedder
from src.memory.embedding_index import EmbeddingIndex


def test_tfidf_backend_fits_and_encodes():
    e = EventEmbedder(EmbedderConfig(backend="tfidf",
                                     tfidf_ngram_min=2, tfidf_ngram_max=3,
                                     tfidf_max_features=500))
    texts = ["earnings beat expectations", "净利润同比下滑 20%", "新产品发布",
             "earnings missed", "净利润同比增长 30%"]
    e.fit(texts)
    M = e.encode(texts)
    assert M.shape[0] == len(texts)
    assert M.shape[1] == e.dim
    # L2-normalised → dot product == cosine
    norms = np.linalg.norm(M, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_tfidf_similar_texts_have_higher_similarity():
    e = EventEmbedder(EmbedderConfig(backend="tfidf",
                                     tfidf_ngram_min=2, tfidf_ngram_max=4)).fit([
        "净利润同比增长", "净利润同比下滑", "新产品发布会"
    ])
    same = e.encode(["净利润同比增长"])
    similar = e.encode(["净利润同比增长 20%"])
    different = e.encode(["天气晴朗适合出游"])
    s_same = float((same @ similar.T)[0, 0])
    s_diff = float((same @ different.T)[0, 0])
    assert s_same > s_diff


def test_embedding_index_brute_force_topk():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((20, 16)).astype(np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    idx = EmbeddingIndex(M)
    q = M[3].copy()  # exact match should rank first
    hits = idx.search(q, top_k=5)
    assert len(hits) == 5
    assert hits[0].idx == 3
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_embedding_index_respects_mask():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((10, 8)).astype(np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    idx = EmbeddingIndex(M)
    q = M[5].copy()
    mask = np.ones(10, dtype=bool)
    mask[5] = False                    # forbid the exact match
    hits = idx.search(q, top_k=3, allow_mask=mask)
    assert all(h.idx != 5 for h in hits)
