"""
scripts/09_build_embeddings.py  (V2, spec §16.2)

Fit the event embedder on the LLM event table and write:
    data/processed/event_embeddings.parquet  ← [news_id, emb_0, emb_1, ...]
    outputs/models/event_embedder.joblib     ← fitted TF-IDF (or marker for ST)
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.llm.event_embedder import EmbedderConfig, EventEmbedder
from src.utils import ensure_dir, get_logger, load_yaml, save_parquet

log = get_logger("scripts.09_build_embeddings")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/embedding.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    event_table_path = Path(cfg["paths"]["event_table"])
    if not event_table_path.exists():
        log.error("event table missing: %s — run 01_llm_structure_events.py first.",
                  event_table_path)
        return 2
    events = pd.read_parquet(event_table_path)
    if events.empty:
        log.warning("event table is empty; nothing to embed.")
        return 0

    texts = (events.get("event_summary", "").fillna("").astype(str)
             + " "
             + events.get("evidence_span", "").fillna("").astype(str)).tolist()

    emb_cfg = EmbedderConfig(
        backend=cfg.get("backend", "tfidf"),
        st_model_name=cfg.get("st_model_name", "paraphrase-multilingual-MiniLM-L12-v2"),
        tfidf_ngram_min=cfg.get("tfidf_ngram_min", 2),
        tfidf_ngram_max=cfg.get("tfidf_ngram_max", 4),
        tfidf_max_features=cfg.get("tfidf_max_features", 5000),
        tfidf_analyzer=cfg.get("tfidf_analyzer", "char_wb"),
        batch_size=cfg.get("batch_size", 64),
        device=cfg.get("device", "cpu"),
    )
    embedder = EventEmbedder(emb_cfg).fit(texts)
    log.info("embedder backend=%s dim=%d", embedder.backend, embedder.dim)
    matrix = embedder.encode(texts)

    # Build embedding columns in one shot to avoid fragmented DataFrame warnings.
    emb_cols = [f"emb_{i}" for i in range(matrix.shape[1])]
    emb_df = pd.DataFrame(matrix, columns=emb_cols)
    df = pd.concat(
        [pd.DataFrame({"news_id": events["news_id"].astype(str).values}), emb_df],
        axis=1,
    )
    save_parquet(df, cfg["paths"]["embeddings_out"])
    log.info("wrote %d × %d embeddings → %s", *matrix.shape, cfg["paths"]["embeddings_out"])

    embedder_out = Path(cfg["paths"]["embedder_out"])
    ensure_dir(embedder_out)
    embedder.save(str(embedder_out))
    log.info("saved fitted embedder → %s", embedder_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
