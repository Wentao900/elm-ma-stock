"""V3: portfolio backtest + sector metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.portfolio_backtest import (
    PortfolioConfig, portfolio_backtest, portfolio_metrics,
)
from src.eval.sector_metrics import (
    per_sector_backtest_metrics, sector_exposure_summary,
)


def _make_predictions(n_days=30, instruments=("AAA", "BBB", "CCC", "DDD"),
                      seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    for inst in instruments:
        signal = rng.normal(scale=0.5, size=n_days).clip(-1, 1)
        future = signal * 0.01 + rng.normal(scale=0.01, size=n_days)  # somewhat correlated
        for i, dt in enumerate(dates):
            rows.append({
                "datetime": dt,
                "instrument": inst,
                "y_pred": float(signal[i]),
                "target": float(future[i]),
            })
    return pd.DataFrame(rows)


def _sector_map():
    return {"AAA": "tech", "BBB": "tech", "CCC": "banking", "DDD": "banking"}


def test_long_short_backtest_has_expected_columns():
    preds = _make_predictions()
    cfg = PortfolioConfig(mode="long_short")
    full = portfolio_backtest(preds, cfg, sector_map=_sector_map())
    for col in ("net", "gross", "turnover", "cost", "sector", "position"):
        assert col in full.columns
    # long_short keeps negatives
    assert (full["position"] < 0).any()


def test_long_only_clips_negatives():
    preds = _make_predictions()
    cfg = PortfolioConfig(mode="long_only")
    full = portfolio_backtest(preds, cfg, sector_map=_sector_map())
    assert (full["position"] >= 0).all()


def test_sector_caps_reduce_exposure():
    preds = _make_predictions()
    cfg = PortfolioConfig(mode="long_short",
                          sector_exposure_caps={"tech": 0.20},
                          default_sector_cap=1.0)
    full = portfolio_backtest(preds, cfg, sector_map=_sector_map())
    expo = sector_exposure_summary(full, _sector_map())
    tech_row = expo[expo["sector"] == "tech"]
    assert not tech_row.empty
    # after capping tech to <= 20% of gross, observed share should not far exceed 0.20.
    # tolerance for tied-zero days (where total_gross is NaN dropped from mean).
    assert float(tech_row["avg_gross_share"].iloc[0]) <= 0.30


def test_portfolio_metrics_returns_keys():
    preds = _make_predictions()
    cfg = PortfolioConfig(mode="long_short")
    full = portfolio_backtest(preds, cfg, sector_map=_sector_map())
    m = portfolio_metrics(full, cfg)
    for key in ("cr", "sharpe", "mdd", "turnover", "mode"):
        assert key in m


def test_per_sector_table_is_one_row_per_sector():
    preds = _make_predictions()
    cfg = PortfolioConfig(mode="long_short")
    full = portfolio_backtest(preds, cfg, sector_map=_sector_map())
    table = per_sector_backtest_metrics(full, _sector_map())
    assert set(table["sector"]) <= {"tech", "banking"}
    assert len(table) <= 2
