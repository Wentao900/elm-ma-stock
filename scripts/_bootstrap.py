"""Tiny shim that makes `src.*` importable from script files.

Each script imports this module first; it appends the repository root to
sys.path so the layout works whether you run scripts from the repo root or
from the `scripts/` directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
