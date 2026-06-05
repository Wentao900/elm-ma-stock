"""
Module: src/communication/message_schema.py

Implements the unified AgentMessage protocol mandated by spec §6.3.
No agent in this project is allowed to emit a free-form string that is
then consumed as a decision; the coordinator only consumes objects of
type `AgentMessage`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


EvidenceType = str   # "numerical" | "event" | "memory" | "risk"
Direction = str      # "up" | "down" | "neutral"
RiskLevel = str      # "low" | "medium" | "high" | "extreme"


_VALID_EVIDENCE = {"numerical", "event", "memory", "risk"}
_VALID_DIRECTION = {"up", "down", "neutral"}
_VALID_RISK = {"low", "medium", "high", "extreme"}


@dataclass
class AgentMessage:
    agent_name: str
    evidence_type: EvidenceType
    direction: Direction
    score: float                       # in [-1, 1], up=+, down=-
    confidence: float                  # in [0, 1]
    evidence_ids: List[str] = field(default_factory=list)
    risk_level: RiskLevel = "low"
    risk_score: float = 0.0            # in [0, 1]
    veto: bool = False
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.evidence_type not in _VALID_EVIDENCE:
            raise ValueError(f"invalid evidence_type={self.evidence_type!r}")
        if self.direction not in _VALID_DIRECTION:
            raise ValueError(f"invalid direction={self.direction!r}")
        if self.risk_level not in _VALID_RISK:
            raise ValueError(f"invalid risk_level={self.risk_level!r}")
        self.score = float(max(-1.0, min(1.0, self.score)))
        self.confidence = float(max(0.0, min(1.0, self.confidence)))
        self.risk_score = float(max(0.0, min(1.0, self.risk_score)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentMessage":
        return cls(**d)

    @staticmethod
    def direction_from_score(score: float, threshold: float = 0.0) -> Direction:
        if score > threshold:
            return "up"
        if score < -threshold:
            return "down"
        return "neutral"
