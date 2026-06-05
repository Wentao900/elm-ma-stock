"""Offline tests for fetch_news + load_public_news.

We inject a stub akshare module so the tests do NOT touch the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.fetch_news import (
    CANONICAL_COLUMNS,
    fetch_announcements_cninfo,
    fetch_announcements_cninfo_resumable,
    fetch_news_cls,
    fetch_news_em,
    merge_sources,
)
from src.data.load_public_news import load_astock, load_fnspid, load_generic


# ----------------------------- stubs ----------------------------------
def _stub_cninfo(rows):
    df = pd.DataFrame(rows)
    return SimpleNamespace(stock_zh_a_disclosure_report_cninfo=lambda **kw: df,
                           stock_news_em=lambda **kw: df,
                           stock_zh_a_alerts_cls=lambda **kw: df)


def _stub_em():
    df = pd.DataFrame([
        {"关键词": "k1", "新闻标题": "T1", "新闻内容": "C1",
         "发布时间": "2024-01-02 09:00", "文章来源": "em", "新闻链接": "u1"},
        {"关键词": "k2", "新闻标题": "T2", "新闻内容": "C2",
         "发布时间": "2024-01-02 10:00", "文章来源": "em", "新闻链接": "u2"},
    ])
    return SimpleNamespace(stock_news_em=lambda symbol: df)


def _stub_cls():
    df = pd.DataFrame([
        {"时间": "2024-01-02 09:00", "标题": "央行降息", "内容": "央行宣布..."},
        {"时间": "2024-01-02 09:15", "标题": "板块异动", "内容": "新能源..."},
    ])
    return SimpleNamespace(stock_zh_a_alerts_cls=lambda: df)


# ----------------------------- tests ----------------------------------
def test_fetch_announcements_cninfo_schema():
    rows = [{
        "代码": "600519", "简称": "贵州茅台", "公告标题": "2023 年报",
        "公告时间": "2024-04-01", "公告链接": "u", "公告类型": "定期报告",
    }, {
        "代码": "600519", "简称": "贵州茅台", "公告标题": "分红预案",
        "公告时间": "2024-04-15", "公告链接": "u2", "公告类型": "权益分派",
    }]
    df = fetch_announcements_cninfo(["600519"], start="2024-01-01", end="2024-12-31",
                                    sleep_seconds=0.0, ak_module=_stub_cninfo(rows))
    assert list(df.columns) == CANONICAL_COLUMNS
    assert len(df) == 2
    assert df["source"].iloc[0] == "cninfo_announcement"
    assert pd.api.types.is_datetime64_any_dtype(df["publish_time"])


def test_fetch_news_em_schema():
    df = fetch_news_em(["600519"], sleep_seconds=0.0, ak_module=_stub_em())
    assert list(df.columns) == CANONICAL_COLUMNS
    assert len(df) == 2
    assert df["source"].iloc[0].startswith("eastmoney/")
    assert df["stock_id"].iloc[0] == "600519"


def test_fetch_news_cls_returns_market_wide():
    df = fetch_news_cls(sleep_seconds=0.0, ak_module=_stub_cls())
    assert list(df.columns) == CANONICAL_COLUMNS
    assert (df["stock_id"] == "").all()
    assert (df["source"] == "cls_telegram").all()


def test_merge_sources_dedups():
    df1 = pd.DataFrame([{"news_id": "a", "stock_id": "x", "publish_time": pd.Timestamp("2024-01-01"),
                          "title": "t", "content": "c", "source": "s1"}])
    df2 = pd.DataFrame([{"news_id": "a", "stock_id": "x", "publish_time": pd.Timestamp("2024-01-01"),
                          "title": "t", "content": "c", "source": "s2"},
                         {"news_id": "b", "stock_id": "x", "publish_time": pd.Timestamp("2024-01-02"),
                          "title": "t2", "content": "c2", "source": "s2"}])
    merged = merge_sources(df1, df2)
    assert len(merged) == 2
    assert set(merged["news_id"]) == {"a", "b"}


def test_load_fnspid(tmp_path):
    p = tmp_path / "fnspid.csv"
    pd.DataFrame([
        {"Date": "2023-05-01", "Article_title": "AAPL beats", "Stock_symbol": "AAPL",
         "Url": "u", "Publisher": "Reuters", "Article": "Apple reported..."},
        {"Date": "2023-05-02", "Article_title": "MSFT deal",  "Stock_symbol": "MSFT",
         "Url": "u2", "Publisher": "Bloomberg", "Article": "Microsoft..."},
    ]).to_csv(p, index=False)
    df = load_fnspid(str(p))
    assert list(df.columns) == CANONICAL_COLUMNS
    assert len(df) == 2
    assert set(df["stock_id"]) == {"AAPL", "MSFT"}


def test_load_astock(tmp_path):
    p = tmp_path / "astock.csv"
    pd.DataFrame([
        {"date": "2024-01-02", "code": "600519", "title": "茅台公告", "content": "公告..."},
        {"date": "2024-01-03", "code": "000001", "title": "平安业绩", "content": "业绩..."},
    ]).to_csv(p, index=False)
    df = load_astock(str(p))
    assert list(df.columns) == CANONICAL_COLUMNS
    assert df["stock_id"].iloc[0] == "600519"
    assert df["stock_id"].iloc[1] == "000001"


def test_load_generic_with_column_map(tmp_path):
    p = tmp_path / "my.csv"
    pd.DataFrame([
        {"日期": "2024-01-02", "代码": "300750", "标题": "宁德新厂", "正文": "扩产..."},
    ]).to_csv(p, index=False)
    df = load_generic(str(p), column_map={
        "日期": "publish_time", "代码": "stock_id",
        "标题": "title", "正文": "content",
    })
    assert len(df) == 1
    assert df["stock_id"].iloc[0] == "300750"
    assert df["source"].iloc[0] == "user_provided"


def test_load_generic_requires_title(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame([{"x": 1}]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="title"):
        load_generic(str(p))


def test_fetch_cninfo_resumable_checkpoint(tmp_path):
    rows = [{
        "代码": "600519", "简称": "贵州茅台", "公告标题": "年报",
        "公告时间": "2024-04-01", "公告链接": "u", "公告类型": "定期报告",
    }]
    stub = _stub_cninfo(rows)
    ckpt = tmp_path / "ckpt.json"
    sym_dir = tmp_path / "by_symbol"
    out = tmp_path / "news_raw.parquet"

    df1 = fetch_announcements_cninfo_resumable(
        ["600519"], start="2024-01-01", end="2024-12-31",
        checkpoint_path=ckpt, symbols_dir=sym_dir, output_path=out,
        sleep_seconds=0.0, ak_module=stub,
    )
    assert len(df1) == 1
    assert ckpt.exists()
    assert (sym_dir / "600519.parquet").exists()

    # Second run should skip network (stub not called again for completed symbol).
    df2 = fetch_announcements_cninfo_resumable(
        ["600519", "000001"], start="2024-01-01", end="2024-12-31",
        checkpoint_path=ckpt, symbols_dir=sym_dir, output_path=out,
        sleep_seconds=0.0, ak_module=stub,
    )
    assert len(df2) >= 1
    assert (sym_dir / "000001.parquet").exists()
