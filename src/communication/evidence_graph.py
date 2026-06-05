"""
Module: src/communication/evidence_graph.py

A small in-memory store of AgentMessages keyed by (date, stock_id).
Used by the coordinator for post-hoc analysis (Section 7.3 'Agent process metrics').
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from .message_schema import AgentMessage


class EvidenceGraph:
    def __init__(self) -> None:
        self._store: Dict[Tuple[str, str], List[AgentMessage]] = defaultdict(list)

    def add(self, date: str, stock_id: str, msg: AgentMessage) -> None:
        self._store[(date, stock_id)].append(msg)

    def get(self, date: str, stock_id: str) -> List[AgentMessage]:
        return list(self._store.get((date, stock_id), []))

    def items(self):
        return self._store.items()

    def __len__(self) -> int:
        return len(self._store)
