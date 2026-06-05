"""Lightweight logger wrapper around the stdlib `logging` module."""
from __future__ import annotations

import logging
import sys
from typing import Optional

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"

_configured = False


def _configure_root(level: int = logging.INFO) -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FMT, _DATEFMT))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    _configured = True


def get_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    _configure_root(level)
    return logging.getLogger(name if name else "elm_ma")
