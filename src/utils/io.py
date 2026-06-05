"""
Module: src/utils/io.py

Reference:
- Repository: yaml/pyyaml (MIT), apache/arrow via pyarrow (Apache-2.0)
- Usage: standard public API only; no source copied.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import pandas as pd
import yaml

PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    p = Path(path)
    if p.suffix:
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: PathLike) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(obj: dict[str, Any], path: PathLike) -> None:
    ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def load_parquet(path: PathLike) -> pd.DataFrame:
    return pd.read_parquet(path)


def save_parquet(df: pd.DataFrame, path: PathLike) -> None:
    ensure_dir(path)
    df.to_parquet(path, index=False)
