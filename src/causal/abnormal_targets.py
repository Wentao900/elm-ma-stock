from __future__ import annotations

import numpy as np
import pandas as pd


def add_abnormal_targets(
    price_features: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5, 10),
    min_sector_peers: int = 5,
) -> pd.DataFrame:
    if price_features.empty:
        return price_features.copy()
    out = price_features.copy()
    if "datetime" not in out.columns or "instrument" not in out.columns:
        return out
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    if "sector" not in out.columns:
        out["sector"] = "unknown"
    out["sector"] = out["sector"].astype(str).fillna("unknown")

    for h in horizons:
        target_col = f"target_ret_{int(h)}d"
        if target_col not in out.columns:
            continue
        unique = out[["datetime", "instrument", "sector", target_col]].copy()
        unique[target_col] = pd.to_numeric(unique[target_col], errors="coerce")
        unique = unique.dropna(subset=["datetime", "instrument", target_col])
        unique = unique.drop_duplicates(["datetime", "instrument"], keep="last")
        if unique.empty:
            continue

        market_stats = unique.groupby("datetime", dropna=False)[target_col].agg(["sum", "count"]).rename(
            columns={"sum": "market_sum", "count": "market_count"}
        )
        unique = unique.merge(market_stats, on="datetime", how="left")
        market_peers = (unique["market_count"] - 1).clip(lower=0)
        market_cf = (unique["market_sum"] - unique[target_col]) / market_peers.replace(0, np.nan)

        sector_stats = unique.groupby(["datetime", "sector"], dropna=False)[target_col].agg(["sum", "count"]).rename(
            columns={"sum": "sector_sum", "count": "sector_count"}
        )
        unique = unique.merge(sector_stats, on=["datetime", "sector"], how="left")
        sector_peers = (unique["sector_count"] - 1).clip(lower=0)
        sector_cf = (unique["sector_sum"] - unique[target_col]) / sector_peers.replace(0, np.nan)
        use_sector = (unique["sector"].ne("unknown")) & (sector_peers >= int(min_sector_peers)) & sector_cf.notna()

        cf_col = f"target_counterfactual_ret_{int(h)}d"
        peer_col = f"target_counterfactual_n_peers_{int(h)}d"
        source_col = f"target_counterfactual_source_{int(h)}d"
        abnormal_col = f"target_abnormal_ret_{int(h)}d"
        unique[cf_col] = np.where(use_sector, sector_cf, market_cf)
        unique[peer_col] = np.where(use_sector, sector_peers, market_peers).astype(float)
        unique[source_col] = np.where(use_sector, "sector_leave_one_out", "market_leave_one_out")
        unique[abnormal_col] = unique[target_col] - unique[cf_col]

        merge_cols = ["datetime", "instrument", cf_col, peer_col, source_col, abnormal_col]
        out = out.drop(columns=[c for c in merge_cols[2:] if c in out.columns], errors="ignore")
        out = out.merge(unique[merge_cols], on=["datetime", "instrument"], how="left")
    return out
