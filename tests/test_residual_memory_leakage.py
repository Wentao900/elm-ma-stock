from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("leakage_audit", ROOT / "scripts/28_audit_residual_memory_leakage.py")
leakage_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(leakage_audit)  # type: ignore[union-attr]


def test_leakage_audit_passes_causal_rows():
    df = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-10"]),
        "instrument": ["A"],
        "activated": [True],
        "n_matches": [3],
        "min_memory_outcome_available_date": pd.to_datetime(["2023-12-01"]),
        "max_memory_outcome_available_date": pd.to_datetime(["2023-12-29"]),
    })
    summary, failures = leakage_audit.audit_prediction(df)
    assert summary["status"].tolist() == ["pass", "pass"]
    assert failures.empty


def test_leakage_audit_detects_future_memory_and_frozen_cutoff():
    df = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-10", "2024-02-01"]),
        "instrument": ["A", "B"],
        "activated": [True, True],
        "n_matches": [3, 2],
        "min_memory_outcome_available_date": pd.to_datetime(["2023-12-01", "2024-01-02"]),
        "max_memory_outcome_available_date": pd.to_datetime(["2024-01-10", "2024-01-15"]),
    })
    summary, failures = leakage_audit.audit_prediction(df, memory_mode="frozen", memory_cutoff="2023-12-31")
    assert "fail" in summary["status"].tolist()
    assert not failures.empty
