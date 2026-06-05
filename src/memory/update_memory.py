"""
Module: src/memory/update_memory.py

Append new realised cases to the memory bank (e.g. once a forward horizon has
fully matured). The bank is parquet-backed; updates are row-level appends.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def append_to_memory(memory_bank_path: str, new_rows: pd.DataFrame) -> pd.DataFrame:
    p = Path(memory_bank_path)
    if p.exists():
        existing = pd.read_parquet(p)
        merged = pd.concat([existing, new_rows], ignore_index=True)
    else:
        merged = new_rows.copy()
        p.parent.mkdir(parents=True, exist_ok=True)
    merged = merged.drop_duplicates(subset=["event_id", "instrument"], keep="last")
    merged.to_parquet(p, index=False)
    return merged
