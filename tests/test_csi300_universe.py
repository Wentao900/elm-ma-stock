"""Tests for CSI300 universe loader."""
from __future__ import annotations

from pathlib import Path

from src.data.csi300_universe import load_csi300_history, normalize_a_share_symbol, symbols_in_period


def test_normalize_symbol():
    assert normalize_a_share_symbol("SZ000001") == "000001"
    assert normalize_a_share_symbol("600519") == "600519"


def test_symbols_in_period_from_cache(tmp_path: Path):
    csv = tmp_path / "csi300.csv"
    csv.write_text(
        "symbol,name,opt-in,opt-out\n"
        "SZ000001,ping,2010-01-01,\n"
        "SH600519,moutai,2016-01-01,2020-06-01\n",
        encoding="utf-8",
    )
    hist = load_csi300_history(cache_path=csv)
    syms = symbols_in_period(hist, "2015-01-01", "2019-12-31")
    assert "000001" in syms
    assert "600519" in syms
