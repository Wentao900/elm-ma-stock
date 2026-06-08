"""
Utilities for building reproducible CSI300 sector mappings.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from .csi300_universe import load_csi300_history, normalize_a_share_symbol, symbols_in_period
from ..utils import ensure_dir, get_logger, load_yaml

log = get_logger("elm_ma.data.sector_mapping")

SECTOR_SLUGS = {
    "农林牧渔": "agriculture",
    "基础化工": "chemicals",
    "钢铁": "steel",
    "有色金属": "nonferrous_metals",
    "电子": "electronics",
    "家用电器": "home_appliances",
    "食品饮料": "food_beverage",
    "纺织服饰": "textile_apparel",
    "轻工制造": "light_manufacturing",
    "医药生物": "pharmaceuticals",
    "公用事业": "utilities",
    "交通运输": "transportation",
    "房地产": "real_estate",
    "商贸零售": "retail",
    "社会服务": "social_services",
    "综合": "conglomerates",
    "建筑材料": "building_materials",
    "建筑装饰": "construction",
    "电力设备": "electrical_equipment",
    "国防军工": "defense",
    "计算机": "computer",
    "传媒": "media",
    "通信": "telecom",
    "银行": "banking",
    "非银金融": "non_bank_finance",
    "汽车": "automobile",
    "机械设备": "machinery",
    "煤炭": "coal",
    "石油石化": "petrochemicals",
    "环保": "environmental_protection",
    "美容护理": "beauty_care",
}


def sector_slug(name: str) -> str:
    text = str(name).strip()
    if text in SECTOR_SLUGS:
        return SECTOR_SLUGS[text]
    slug = re.sub(r"\W+", "_", text.lower()).strip("_")
    return slug or "unknown"


def csi300_symbols_and_names(data_config: str | Path) -> pd.DataFrame:
    cfg = load_yaml(data_config)
    uni = cfg.get("universe", {})
    history = load_csi300_history(Path(uni.get("history_cache", "data/raw/index/csi300_history.csv")))
    start = uni.get("membership_start", cfg["date_range"]["start"])
    end = uni.get("membership_end", cfg["date_range"]["end"])
    symbols = symbols_in_period(history, start, end)
    h = history.copy()
    h["symbol"] = h["symbol"].map(normalize_a_share_symbol)
    names = h.drop_duplicates("symbol", keep="last").set_index("symbol")["name"].to_dict()
    return pd.DataFrame({"symbol": symbols, "name": [names.get(s, s) for s in symbols]})


def _akshare_version() -> str:
    try:
        import akshare as ak
        return getattr(ak, "__version__", "unknown")
    except Exception:
        return "unavailable"


def fetch_sw_first_level_snapshot() -> pd.DataFrame:
    import akshare as ak

    industries = ak.sw_index_first_info()
    rows: list[dict[str, Any]] = []
    for _, industry in industries.iterrows():
        code = str(industry["行业代码"]).split(".")[0]
        name = str(industry["行业名称"])
        log.info("fetch SW first-level constituents: %s %s", code, name)
        try:
            cons = ak.index_component_sw(symbol=code)
        except Exception as exc:
            log.warning("skip SW industry %s %s: %s", code, name, exc)
            continue
        if "证券代码" not in cons.columns:
            log.warning("skip SW industry %s %s: missing 证券代码 in %s", code, name, list(cons.columns))
            continue
        for _, row in cons.iterrows():
            rows.append({
                "symbol": normalize_a_share_symbol(str(row["证券代码"])),
                "name": str(row.get("证券名称", "")),
                "sector_name_cn": name,
                "sector_code": code,
                "source_weight": row.get("最新权重"),
                "source_in_date": row.get("计入日期"),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("AkShare SW industry snapshot is empty")
    out = out.drop_duplicates(subset=["symbol"], keep="first").reset_index(drop=True)
    return out


def fetch_sina_sector_snapshot() -> pd.DataFrame:
    import akshare as ak

    sectors = ak.stock_sector_spot(indicator="新浪行业")
    rows: list[dict[str, Any]] = []
    for _, sec in sectors.iterrows():
        label = str(sec["label"])
        name = str(sec["板块"])
        log.info("fetch Sina sector constituents: %s %s", label, name)
        try:
            cons = ak.stock_sector_detail(sector=label)
        except Exception as exc:
            log.warning("skip Sina sector %s %s: %s", label, name, exc)
            continue
        if "code" not in cons.columns:
            continue
        for _, row in cons.iterrows():
            rows.append({
                "symbol": normalize_a_share_symbol(str(row["code"])),
                "name": str(row.get("name", "")),
                "sector_name_cn": name,
                "sector_code": label,
                "source_weight": None,
                "source_in_date": None,
                "taxonomy": "新浪行业",
                "source_function": "stock_sector_spot + stock_sector_detail",
            })
    return pd.DataFrame(rows)


def load_or_fetch_snapshot(raw_cache: str | Path, refresh: bool = False, offline: bool = False) -> pd.DataFrame:
    raw_cache = Path(raw_cache)
    if raw_cache.exists() and (offline or not refresh):
        return pd.read_parquet(raw_cache)
    if offline:
        raise FileNotFoundError(f"offline requested but raw cache is missing: {raw_cache}")
    sw = fetch_sw_first_level_snapshot()
    sw["taxonomy"] = "申万一级行业"
    sw["source_function"] = "sw_index_first_info + index_component_sw"
    sina = fetch_sina_sector_snapshot()
    snapshot = pd.concat([sina, sw], ignore_index=True)
    snapshot = snapshot.drop_duplicates(subset=["symbol"], keep="last").reset_index(drop=True)
    ensure_dir(raw_cache)
    snapshot.to_parquet(raw_cache, index=False)
    return snapshot


def load_overrides(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    cfg = load_yaml(p)
    rows = cfg.get("overrides", []) if isinstance(cfg, dict) else []
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    required = {"symbol", "sector_name_cn", "source"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"sector overrides missing columns: {missing}")
    out["symbol"] = out["symbol"].map(normalize_a_share_symbol)
    out["name"] = out.get("name", out["symbol"])
    out["sector_code"] = out.get("sector_code", "override")
    out["confidence"] = "override"
    return out


def build_sector_map(data_config: str | Path, raw_cache: str | Path,
                     refresh: bool = False, offline: bool = False,
                     overrides: str | Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    universe = csi300_symbols_and_names(data_config)
    snapshot = load_or_fetch_snapshot(raw_cache, refresh=refresh, offline=offline)
    snapshot = snapshot.copy()
    snapshot["symbol"] = snapshot["symbol"].map(normalize_a_share_symbol)
    override_df = load_overrides(overrides)
    if not override_df.empty:
        snapshot = pd.concat([snapshot, override_df], ignore_index=True)
        snapshot = snapshot.drop_duplicates(subset=["symbol"], keep="last")

    keep_cols = ["symbol", "sector_name_cn", "sector_code", "taxonomy", "source_function"]
    for col in keep_cols:
        if col not in snapshot.columns:
            snapshot[col] = None
    merged = universe.merge(
        snapshot[keep_cols].drop_duplicates("symbol"),
        on="symbol", how="left",
    )
    merged["sector_name_cn"] = merged["sector_name_cn"].fillna("unknown")
    merged["sector"] = merged["sector_name_cn"].map(sector_slug)
    merged["taxonomy"] = merged["taxonomy"].fillna("unresolved")
    merged["source"] = "akshare"
    merged["source_function"] = merged["source_function"].fillna("unresolved")
    merged["source_snapshot_date"] = date.today().isoformat()
    merged["akshare_version"] = _akshare_version()
    merged["confidence"] = merged["sector"].where(merged["sector"].eq("unknown"), "primary")
    merged.loc[merged["sector"].eq("unknown"), "confidence"] = "unresolved"
    merged["notes"] = ""
    cols = [
        "symbol", "name", "sector", "sector_name_cn", "taxonomy", "source",
        "source_function", "source_snapshot_date", "akshare_version", "confidence", "notes",
    ]
    mapped = int((merged["sector"] != "unknown").sum())
    total = int(len(merged))
    coverage = {
        "total_symbols": total,
        "mapped_symbols": mapped,
        "unknown_symbols": total - mapped,
        "symbol_coverage": mapped / total if total else 0.0,
        "unknown": merged.loc[merged["sector"].eq("unknown"), ["symbol", "name"]].to_dict("records"),
        "taxonomy": sorted(merged.loc[merged["sector"] != "unknown", "taxonomy"].dropna().unique().tolist()),
        "source_function": sorted(merged.loc[merged["sector"] != "unknown", "source_function"].dropna().unique().tolist()),
        "akshare_version": _akshare_version(),
        "source_snapshot_date": date.today().isoformat(),
    }
    return merged[cols].sort_values("symbol").reset_index(drop=True), coverage


def save_sector_map(df: pd.DataFrame, output: str | Path, coverage: dict[str, Any],
                    coverage_output: str | Path) -> None:
    ensure_dir(output)
    df.to_csv(output, index=False)
    ensure_dir(coverage_output)
    with open(coverage_output, "w", encoding="utf-8") as f:
        json.dump(coverage, f, ensure_ascii=False, indent=2)
