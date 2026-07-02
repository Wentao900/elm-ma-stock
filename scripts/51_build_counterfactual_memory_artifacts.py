from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import os
from pathlib import Path

import pandas as pd

from src.memory import (
    build_counterfactual_case_artifacts,
    build_counterfactual_case_token_frame,
    default_counterfactual_feature_columns,
    train_panel_learned_retriever,
)
from src.utils import ensure_dir, save_parquet


def _normalise_prediction(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    if "base_pred" not in out.columns and "qlib_pred" in out.columns:
        out["base_pred"] = pd.to_numeric(out["qlib_pred"], errors="coerce")
    return out


def _write_token_frame_shards(
    panel: pd.DataFrame,
    *,
    key_cols: list[str],
    horizon: int,
    top_k: int,
    out_dir: Path,
    learned_retriever,
    dates_per_shard: int,
    skip_existing: bool,
    shard_index: int | None = None,
    shard_stride: int = 1,
) -> list[Path]:
    ensure_dir(out_dir)
    unique_dates = sorted(pd.to_datetime(panel["datetime"], errors="coerce").dropna().dt.normalize().unique().tolist())
    shard_paths: list[Path] = []
    shard_slots = list(range(0, len(unique_dates), max(dates_per_shard, 1)))
    for slot_id, start in enumerate(shard_slots):
        if shard_index is not None and int(shard_stride) > 1 and (slot_id % int(shard_stride)) != int(shard_index):
            continue
        shard_dates = unique_dates[start : start + max(dates_per_shard, 1)]
        shard_name = f"token_frame_{pd.Timestamp(shard_dates[0]).strftime('%Y%m%d')}_{pd.Timestamp(shard_dates[-1]).strftime('%Y%m%d')}.parquet"
        shard_path = out_dir / shard_name
        shard_paths.append(shard_path)
        if skip_existing and shard_path.exists():
            continue
        shard_end = pd.Timestamp(shard_dates[-1]).normalize()
        shard_panel = panel.loc[pd.to_datetime(panel["datetime"], errors="coerce").dt.normalize() <= shard_end].copy()
        token_df = build_counterfactual_case_token_frame(
            shard_panel,
            key_cols=key_cols,
            horizon=int(horizon),
            top_k=int(top_k),
            learned_retriever=learned_retriever,
            target_dates=[pd.Timestamp(x).normalize() for x in shard_dates],
        )
        save_parquet(token_df, shard_path)
    return shard_paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--price-features", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--emit-token-frame", action="store_true")
    ap.add_argument("--token-frame-only", action="store_true")
    ap.add_argument("--learned-retrieval", action="store_true")
    ap.add_argument("--learned-model-type", default="ranker", choices=["classifier", "ranker"])
    ap.add_argument("--learned-max-queries", type=int, default=12000)
    ap.add_argument("--learned-candidates-per-query", type=int, default=96)
    ap.add_argument("--token-shard-dir", default=None)
    ap.add_argument("--token-dates-per-shard", type=int, default=20)
    ap.add_argument("--skip-existing-shards", action="store_true")
    ap.add_argument("--shard-index", type=int, default=None)
    ap.add_argument("--shard-stride", type=int, default=1)
    args = ap.parse_args()

    pred = _normalise_prediction(pd.read_parquet(args.prediction))
    feats = pd.read_parquet(args.price_features).copy()
    feats["datetime"] = pd.to_datetime(feats["datetime"], errors="coerce").dt.normalize()
    feats["instrument"] = feats["instrument"].astype(str)
    panel = pred.merge(feats, on=["datetime", "instrument"], how="left")
    feature_cols = [c for c in feats.columns if c not in {"datetime", "instrument"}]
    key_cols = default_counterfactual_feature_columns(panel, feature_cols)
    learned_retriever = None
    if args.learned_retrieval:
        learned_retriever = train_panel_learned_retriever(
            panel,
            key_cols=key_cols,
            horizon=int(args.horizon),
            max_queries=int(args.learned_max_queries),
            candidates_per_query=int(args.learned_candidates_per_query),
            model_type=str(args.learned_model_type),
        )
    prefix = Path(args.out_prefix)
    ensure_dir(prefix.with_suffix(".placeholder"))
    if not args.token_frame_only:
        feature_df, cases_df = build_counterfactual_case_artifacts(
            panel,
            key_cols=key_cols,
            horizon=int(args.horizon),
            top_k=int(args.top_k),
            learned_retriever=learned_retriever,
        )
        save_parquet(feature_df, prefix.with_name(prefix.name + "_query_features.parquet"))
        save_parquet(cases_df, prefix.with_name(prefix.name + "_topk_cases.parquet"))
    if args.emit_token_frame:
        if args.token_shard_dir:
            _write_token_frame_shards(
                panel,
                key_cols=key_cols,
                horizon=int(args.horizon),
                top_k=int(args.top_k),
                out_dir=Path(args.token_shard_dir),
                learned_retriever=learned_retriever,
                dates_per_shard=int(args.token_dates_per_shard),
                skip_existing=bool(args.skip_existing_shards),
                shard_index=args.shard_index,
                shard_stride=max(int(args.shard_stride), 1),
            )
        else:
            token_df = build_counterfactual_case_token_frame(
                panel,
                key_cols=key_cols,
                horizon=int(args.horizon),
                top_k=int(args.top_k),
                learned_retriever=learned_retriever,
            )
            save_parquet(token_df, prefix.with_name(prefix.name + "_token_frame.parquet"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
