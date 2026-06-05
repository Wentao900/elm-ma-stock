"""Structured agent communication protocol (spec §6.3)."""
from .message_schema import AgentMessage, EvidenceType, Direction, RiskLevel
from .evidence_graph import EvidenceGraph
from .conflict_detector import compute_conflict, compute_agreement

__all__ = [
    "AgentMessage",
    "EvidenceType",
    "Direction",
    "RiskLevel",
    "EvidenceGraph",
    "compute_conflict",
    "compute_agreement",
]
