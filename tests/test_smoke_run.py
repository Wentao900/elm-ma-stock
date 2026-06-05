"""End-to-end smoke test using synthetic data — no network, no real LLM.

Verifies that the full pipeline (price features → targets → events → memory →
multi-agent → coordinator → backtest metrics) runs without raising and yields
finite numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents import (
    CoordinatorAgent, EventAgent, MemoryLagAgent, NumericalAgent, RiskAgent,
)
from src.communication.message_schema import AgentMessage
from src.data.align_events_to_prices import align_events_to_prices
from src.data.build_price_features import build_price_features
from src.data.build_samples import build_samples
from src.data.build_targets import build_targets
from src.eval.trading_metrics import realised_strategy_returns, trading_metrics
from src.memory.build_memory_bank import build_memory_bank


def _synthetic_prices(n_days: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for inst in ["A", "B"]:
        price = 100.0
        for d in range(n_days):
            ret = rng.normal(0, 0.01)
            price *= (1 + ret)
            rows.append({
                "datetime": pd.Timestamp("2022-01-03") + pd.tseries.offsets.BDay(d),
                "instrument": inst,
                "open":  price * (1 - 0.001),
                "close": price,
                "high":  price * 1.005,
                "low":   price * 0.995,
                "volume": rng.integers(1e5, 1e6),
            })
    return pd.DataFrame(rows)


def _synthetic_events(prices: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    dates = prices["datetime"].drop_duplicates().sort_values().tolist()
    rows = []
    for i, dt in enumerate(dates[::5]):
        for inst in ["A", "B"]:
            rows.append({
                "news_id": f"N{i}_{inst}",
                "stock_id": inst,
                "publish_time": dt,
                "title": "earnings beat",
                "content": "净利润同比增长",
                "event_type": "earnings",
                "event_summary": "earnings beat",
                "sentiment": "positive",
                "impact_direction": rng.choice(["bullish", "bearish"]),
                "impact_horizon": "short_1_3d",
                "relevance_score": 0.7,
                "importance_score": 0.6,
                "confidence": 0.8,
                "affected_entities": [inst],
                "evidence_span": "净利润同比增长",
                "uncertainty_reason": None,
            })
    return pd.DataFrame(rows)


def test_end_to_end_smoke():
    prices = _synthetic_prices()
    feats = build_price_features(prices)
    feats = build_targets(feats, horizons=(1, 3, 5))
    events = _synthetic_events(prices)
    aligned = align_events_to_prices(feats, events, event_window_days=5)
    samples = build_samples(feats, aligned)
    assert "event_signal" in samples.columns

    bank = build_memory_bank(events, feats, horizons=(1, 3, 5), min_history_days=20)
    assert not bank.empty

    # build one sample's agent run
    last = samples.dropna(subset=["target_ret_5d"]).iloc[-1]
    inst = last["instrument"]
    history = feats[(feats["instrument"] == inst) & (feats["datetime"] < last["datetime"])].tail(60)

    agents = {
        "numerical": NumericalAgent(name="numerical", model=None, fallback_to_naive=True),
        "event":     EventAgent(),
        "memory_lag": MemoryLagAgent(horizon_days=5),
        "risk":      RiskAgent(),
    }
    context = {
        "sample_date": last["datetime"],
        "feature_frame": pd.DataFrame([{
            c: last.get(c, 0.0) for c in feats.columns if c.startswith(("ret_", "ma_", "vol_", "rsi", "macd", "high_low_range"))
        }]),
        "events_today": aligned[(aligned["sample_date"] == last["datetime"]) & (aligned["instrument"] == inst)],
        "memory_bank": bank,
        "instrument_history": history,
        "query_pattern": (history["close"].tail(10) / history["close"].tail(10).iloc[0] - 1.0).tolist()
                         if len(history) >= 10 else [0.0] * 10,
        "query_state": {"state_vol": float(last.get("vol_20", 0.0) or 0.0),
                        "state_rsi": float(last.get("rsi", 50.0) or 50.0),
                        "state_ret20": float(last.get("ret_20d", 0.0) or 0.0)},
    }
    msgs = [a.analyse(last.to_dict(), context) for a in agents.values()]
    assert all(isinstance(m, AgentMessage) for m in msgs)

    coord = CoordinatorAgent(signal_threshold=0.0)
    decision = coord.aggregate(msgs)
    assert -1.0 <= decision.position <= 1.0

    # tiny backtest on the sample direction vs. actual return
    signal = pd.Series([decision.position])
    fut = pd.Series([last["target_ret_5d"]])
    ret_df = realised_strategy_returns(signal, fut, shift_bars=0)
    m = trading_metrics(ret_df["net"])
    assert all(np.isfinite(list(m.values())))
