from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("cost_sweep", ROOT / "scripts/31_run_residual_memory_cost_sweep.py")
cost_sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cost_sweep)  # type: ignore[union-attr]


def _panel() -> pd.DataFrame:
    rows = []
    for d in pd.date_range("2024-01-01", periods=8, freq="B"):
        for i in range(20):
            pred = float(i)
            target = i * 0.001
            rows.append({"datetime": d, "instrument": f"s{i}", "target": target, "y_pred": pred})
    return pd.DataFrame(rows)


def test_higher_cost_does_not_increase_net_return():
    df = _panel()
    zero = cost_sweep.cost_metrics(df, model="m", cost_bps=0)
    high = cost_sweep.cost_metrics(df, model="m", cost_bps=50)
    assert zero["net_return"] == zero["gross_return"]
    assert high["net_return"] < zero["net_return"]
    assert high["model"] == "m"
