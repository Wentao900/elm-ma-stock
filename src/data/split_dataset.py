"""
Module: src/data/split_dataset.py

Time-based train / validation / test split. Spec §9: NEVER shuffle randomly
across time; every split boundary is a date cut.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: str
    val_end: str
    test_end: str


def time_based_split(df: pd.DataFrame, train_end: str, val_end: str,
                     test_end: str, date_col: str = "datetime") -> SplitResult:
    d = pd.to_datetime(df[date_col])
    train = df[d <= pd.Timestamp(train_end)].copy()
    val   = df[(d > pd.Timestamp(train_end)) & (d <= pd.Timestamp(val_end))].copy()
    test  = df[(d > pd.Timestamp(val_end)) & (d <= pd.Timestamp(test_end))].copy()
    return SplitResult(train=train, val=val, test=test,
                       train_end=train_end, val_end=val_end, test_end=test_end)


def dump_split_meta(meta: SplitResult, path: str) -> None:
    rec = {
        "train_end": meta.train_end,
        "val_end":   meta.val_end,
        "test_end":  meta.test_end,
        "n_train":   len(meta.train),
        "n_val":     len(meta.val),
        "n_test":    len(meta.test),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
