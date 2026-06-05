"""
Module: src/agents/base_agent.py

Abstract base class for all ELM-MA agents. Each subclass must implement
`analyse()` and return a structured `AgentMessage` (spec §6.3).

Per spec §3.3.1 / §6.3 agents are FORBIDDEN from emitting free-form text as
their decision channel — natural language is only allowed in the `explanation`
field of the AgentMessage.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from ..communication.message_schema import AgentMessage


class BaseAgent(ABC):
    evidence_type: str = "numerical"   # overridden by subclasses

    def __init__(self, name: str, weight: float = 1.0):
        self.name = name
        self.weight = float(weight)

    @abstractmethod
    def analyse(self, sample_row: Dict[str, Any], context: Dict[str, Any]) -> AgentMessage:
        """Inspect a single (date, stock) sample plus context and emit an AgentMessage."""
        raise NotImplementedError

    def _wrap(self, score: float, confidence: float,
              evidence_ids: list[str] | None = None,
              risk_level: str = "low", risk_score: float = 0.0,
              veto: bool = False, explanation: str = "",
              metadata: Dict[str, Any] | None = None) -> AgentMessage:
        return AgentMessage(
            agent_name=self.name,
            evidence_type=self.evidence_type,
            direction=AgentMessage.direction_from_score(score),
            score=score, confidence=confidence,
            evidence_ids=list(evidence_ids or []),
            risk_level=risk_level, risk_score=risk_score,
            veto=veto, explanation=explanation,
            metadata=metadata or {},
        )
