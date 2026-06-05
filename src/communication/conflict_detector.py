"""
Module: src/communication/conflict_detector.py

Implements the conflict / agreement formulas from spec §6.2.6 and §7.3:

    Conflict = 1 - |Σ c_i · s_i| / Σ |c_i · s_i|
    Agreement = fraction of agents whose direction matches the majority.

These are pure-numpy formulas; no external library beyond numpy.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .message_schema import AgentMessage


def compute_conflict(messages: Sequence[AgentMessage]) -> float:
    """Return the conflict score in [0, 1]. 0 = perfectly aligned, 1 = fully opposed."""
    if not messages:
        return 0.0
    weighted = np.array([m.confidence * m.score for m in messages], dtype=float)
    denom = np.sum(np.abs(weighted))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - abs(weighted.sum()) / denom)


def compute_agreement(messages: Sequence[AgentMessage]) -> float:
    """Fraction of agents that side with the majority direction (ignoring 'neutral')."""
    if not messages:
        return 1.0
    dirs = [m.direction for m in messages if m.direction != "neutral"]
    if not dirs:
        return 1.0
    n_up = sum(1 for d in dirs if d == "up")
    n_down = sum(1 for d in dirs if d == "down")
    return max(n_up, n_down) / len(dirs)
