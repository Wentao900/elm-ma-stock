from __future__ import annotations

import numpy as np
import pandas as pd


def add_abnormal_returns(
    memory_bank: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5, 10),
    min_sector_peers: int = 5,
) -> pd.DataFrame:
    if memory_bank.empty:
        return memory_bank.copy()
    out = memory_bank.copy()
    if "anchor_date" not in out.columns or "instrument" not in out.columns:
        return out

    out["anchor_date"] = pd.to_datetime(out["anchor_date"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    if "sector" not in out.columns:
        out["sector"] = "unknown"
    out["sector"] = out["sector"].astype(str).fillna("unknown")
    event_type = out["event_type"].astype(str) if "event_type" in out.columns else pd.Series("unknown", index=out.index)
    impact_direction = out["impact_direction"].astype(str) if "impact_direction" in out.columns else pd.Series("unknown", index=out.index)
    out["_event_key"] = event_type + "|" + impact_direction

    for h in horizons:
        ret_col = f"realised_ret_{int(h)}d"
        if ret_col not in out.columns:
            continue
        unique = out[["anchor_date", "instrument", "sector", "_event_key", ret_col]].copy()
        unique[ret_col] = pd.to_numeric(unique[ret_col], errors="coerce")
        unique = unique.dropna(subset=["anchor_date", "instrument", ret_col])
        unique = unique.drop_duplicates(["anchor_date", "instrument"], keep="last")
        if unique.empty:
            continue

        market_stats = unique.groupby("anchor_date", dropna=False)[ret_col].agg(["sum", "count"]).rename(
            columns={"sum": "market_sum", "count": "market_count"}
        )
        market_key_stats = unique.groupby(["anchor_date", "_event_key"], dropna=False)[ret_col].agg(["sum", "count"]).rename(
            columns={"sum": "market_key_sum", "count": "market_key_count"}
        )
        unique = unique.merge(market_stats, on="anchor_date", how="left")
        unique = unique.merge(market_key_stats, on=["anchor_date", "_event_key"], how="left")
        market_excl_peers = (unique["market_count"] - unique["market_key_count"]).clip(lower=0)
        market_excl_cf = (unique["market_sum"] - unique["market_key_sum"]) / market_excl_peers.replace(0, np.nan)
        market_peers = (unique["market_count"] - 1).clip(lower=0)
        market_cf = (unique["market_sum"] - unique[ret_col]) / market_peers.replace(0, np.nan)

        sector_stats = unique.groupby(["anchor_date", "sector"], dropna=False)[ret_col].agg(["sum", "count"]).rename(
            columns={"sum": "sector_sum", "count": "sector_count"}
        )
        sector_key_stats = unique.groupby(["anchor_date", "sector", "_event_key"], dropna=False)[ret_col].agg(["sum", "count"]).rename(
            columns={"sum": "sector_key_sum", "count": "sector_key_count"}
        )
        unique = unique.merge(sector_stats, on=["anchor_date", "sector"], how="left")
        unique = unique.merge(sector_key_stats, on=["anchor_date", "sector", "_event_key"], how="left")
        sector_excl_peers = (unique["sector_count"] - unique["sector_key_count"]).clip(lower=0)
        sector_excl_cf = (unique["sector_sum"] - unique["sector_key_sum"]) / sector_excl_peers.replace(0, np.nan)
        sector_peers = (unique["sector_count"] - 1).clip(lower=0)
        sector_cf = (unique["sector_sum"] - unique[ret_col]) / sector_peers.replace(0, np.nan)

        use_sector_excl = (unique["sector"].ne("unknown")) & (sector_excl_peers >= int(min_sector_peers)) & sector_excl_cf.notna()
        use_market_excl = (~use_sector_excl) & (market_excl_peers >= int(min_sector_peers)) & market_excl_cf.notna()
        use_sector = (~use_sector_excl) & (~use_market_excl) & (unique["sector"].ne("unknown")) & (sector_peers >= int(min_sector_peers)) & sector_cf.notna()

        unique[f"counterfactual_ret_{int(h)}d"] = np.select(
            [use_sector_excl, use_market_excl, use_sector],
            [sector_excl_cf, market_excl_cf, sector_cf],
            default=market_cf,
        )
        unique[f"counterfactual_n_peers_{int(h)}d"] = np.select(
            [use_sector_excl, use_market_excl, use_sector],
            [sector_excl_peers, market_excl_peers, sector_peers],
            default=market_peers,
        ).astype(float)
        unique[f"counterfactual_source_{int(h)}d"] = np.select(
            [use_sector_excl, use_market_excl, use_sector],
            ["sector_event_excluded", "market_event_excluded", "sector_leave_one_out"],
            default="market_leave_one_out",
        )
        unique[f"abnormal_ret_{int(h)}d"] = unique[ret_col] - unique[f"counterfactual_ret_{int(h)}d"]

        merge_cols = [
            "anchor_date",
            "instrument",
            f"counterfactual_ret_{int(h)}d",
            f"counterfactual_n_peers_{int(h)}d",
            f"counterfactual_source_{int(h)}d",
            f"abnormal_ret_{int(h)}d",
        ]
        out = out.drop(columns=[c for c in merge_cols[2:] if c in out.columns], errors="ignore")
        out = out.merge(unique[merge_cols], on=["anchor_date", "instrument"], how="left")
    return out.drop(columns=["_event_key"], errors="ignore")
