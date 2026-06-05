"""
Module: src/agents/coordinator_agent.py

Reference:
- Repository: TauricResearch/TradingAgents (Apache-2.0) — for the *organisational*
  idea only; no source code copied. We deliberately replace its free-form debate
  loop with the structured AgentMessage protocol and the conflict/risk formulas
  from spec §6.2.6.

Coordinator (spec §6.2.6 / spec §2.2 #3):
    S          = Σ w_i · c_i · s_i
    Conflict   = 1 - |Σ c_i · s_i| / Σ |c_i · s_i|
    Risk       = max risk_score across non-vetoing risk agents (0 if absent)
    S_final    = S · (1 - λ · Conflict) · (1 - μ · Risk)
    Position   = clip(S_final, -p_max, p_max),  or 0 if any veto

Three coordination modes are supported (used by the ablation runner):
    - "conflict_aware" : the formulas above (default).
    - "vote"           : simple majority direction; |position| = average |confidence|.
    - "single"         : average of normalised scores; no conflict / risk gating.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

import numpy as np

from ..communication.conflict_detector import compute_agreement, compute_conflict
from ..communication.message_schema import AgentMessage


_DIR_NUM = {"up": 1.0, "down": -1.0, "neutral": 0.0}


@dataclass
class CoordinatorDecision:
    raw_score: float        # S
    conflict: float         # in [0, 1]
    risk: float             # in [0, 1]
    agreement: float        # in [0, 1]
    final_score: float      # S_final
    position: float         # in [-p_max, p_max]
    direction: str          # up / down / neutral
    veto: bool
    mode: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CoordinatorAgent:
    """Aggregates AgentMessages into a final position. NOT a BaseAgent subclass
    because it does not emit evidence — it consumes evidence."""

    def __init__(self, lambda_conflict: float = 0.5, mu_risk: float = 0.5,
                 p_max: float = 1.0, signal_threshold: float = 0.002,
                 mode: str = "conflict_aware"):
        self.lambda_conflict = float(lambda_conflict)
        self.mu_risk = float(mu_risk)
        self.p_max = float(p_max)
        self.signal_threshold = float(signal_threshold)
        if mode not in {"conflict_aware", "vote", "single"}:
            raise ValueError(f"unknown coordinator mode: {mode}")
        self.mode = mode

    def aggregate(self, messages: List[AgentMessage],
                  weights: Dict[str, float] | None = None) -> CoordinatorDecision:
        if not messages:
            return CoordinatorDecision(0, 0, 0, 1, 0, 0, "neutral", False, self.mode)

        # Pull out risk evidence; risk agents do not vote on direction.
        risk_msgs = [m for m in messages if m.evidence_type == "risk"]
        evidence_msgs = [m for m in messages if m.evidence_type != "risk"]
        any_veto = any(m.veto for m in risk_msgs)
        risk = max((m.risk_score for m in risk_msgs), default=0.0)
        agreement = compute_agreement(evidence_msgs)

        if self.mode == "single":
            s = float(np.mean([m.score for m in evidence_msgs])) if evidence_msgs else 0.0
            conflict = compute_conflict(evidence_msgs)
            s_final = s
        elif self.mode == "vote":
            dirs = [_DIR_NUM[m.direction] for m in evidence_msgs]
            confs = [m.confidence for m in evidence_msgs]
            if not dirs:
                return CoordinatorDecision(0, 0, risk, 1, 0, 0, "neutral", any_veto, self.mode)
            vote = float(np.sign(np.sum(np.sign(dirs))))
            s = vote * float(np.mean(confs))
            conflict = compute_conflict(evidence_msgs)
            s_final = s
        else:  # conflict_aware
            w = weights or {}
            terms = []
            for m in evidence_msgs:
                wi = float(w.get(m.agent_name, 1.0))
                terms.append(wi * m.confidence * m.score)
            s = float(np.sum(terms))
            conflict = compute_conflict(evidence_msgs)
            s_final = s * (1.0 - self.lambda_conflict * conflict) * (1.0 - self.mu_risk * risk)

        if any_veto:
            position = 0.0
        elif abs(s_final) < self.signal_threshold:
            position = 0.0
        else:
            position = float(np.clip(s_final, -self.p_max, self.p_max))
        direction = AgentMessage.direction_from_score(position)

        return CoordinatorDecision(
            raw_score=float(s),
            conflict=float(conflict),
            risk=float(risk),
            agreement=float(agreement),
            final_score=float(s_final),
            position=float(position),
            direction=direction,
            veto=bool(any_veto),
            mode=self.mode,
        )
