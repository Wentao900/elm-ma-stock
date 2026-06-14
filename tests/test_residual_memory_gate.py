from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("gate_audit", ROOT / "scripts/29_audit_residual_memory_gate.py")
gate_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate_audit)  # type: ignore[union-attr]


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-02"]),
        "instrument": ["A", "B", "C"],
        "activated": [True, False, False],
        "high_quality": [True, True, True],
        "residual_significant": [True, True, True],
        "event_type": ["earnings", "risk_event", "earnings"],
        "impact_horizon": ["mid_4_10d", "mid_4_10d", "long_10d_plus"],
        "residual_tstat": [2.6, 3.0, 3.0],
        "memory_confidence": [0.4, 0.4, 0.4],
    })


def test_gate_audit_passes_documented_rule():
    summary, breakdown = gate_audit.audit_gate(_frame())
    assert summary["status"].tolist() == ["pass", "pass"]
    assert not breakdown.empty


def test_gate_audit_detects_excluded_activation():
    df = _frame()
    df.loc[1, "activated"] = True
    summary, _ = gate_audit.audit_gate(df, allow_inconsistency=True)
    assert "fail" in summary["status"].tolist()
