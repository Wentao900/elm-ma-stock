import pytest

from src.agents import CoordinatorAgent
from src.communication.message_schema import AgentMessage
from src.communication.conflict_detector import compute_conflict, compute_agreement


def _msg(name, etype, score, conf, direction="up", risk_score=0.0, risk_level="low", veto=False):
    return AgentMessage(
        agent_name=name, evidence_type=etype, direction=direction,
        score=score, confidence=conf,
        risk_level=risk_level, risk_score=risk_score, veto=veto,
    )


def test_invalid_evidence_type_rejected():
    with pytest.raises(ValueError):
        AgentMessage(
            agent_name="x", evidence_type="bogus",
            direction="up", score=0.5, confidence=0.5,
        )


def test_clipping_into_unit_intervals():
    m = AgentMessage(
        agent_name="x", evidence_type="numerical",
        direction="up", score=5.0, confidence=2.0, risk_score=-0.1,
    )
    assert m.score == 1.0
    assert m.confidence == 1.0
    assert m.risk_score == 0.0


def test_conflict_all_agreeing_is_zero():
    msgs = [_msg("a", "numerical", 0.8, 0.9, "up"),
            _msg("b", "event",     0.6, 0.7, "up")]
    assert compute_conflict(msgs) == pytest.approx(0.0)
    assert compute_agreement(msgs) == 1.0


def test_conflict_perfect_opposition_is_one():
    msgs = [_msg("a", "numerical", +1.0, 1.0, "up"),
            _msg("b", "event",     -1.0, 1.0, "down")]
    assert compute_conflict(msgs) == pytest.approx(1.0)


def test_coordinator_veto_zeros_position():
    msgs = [
        _msg("a", "numerical", +0.8, 0.9, "up"),
        _msg("r", "risk", 0.0, 1.0, "neutral",
             risk_score=0.9, risk_level="extreme", veto=True),
    ]
    coord = CoordinatorAgent(signal_threshold=0.0)
    d = coord.aggregate(msgs)
    assert d.veto is True
    assert d.position == 0.0


def test_coordinator_conflict_penalty_shrinks_position():
    msgs_low_conflict = [
        _msg("a", "numerical", +0.5, 1.0, "up"),
        _msg("b", "event",     +0.5, 1.0, "up"),
    ]
    msgs_high_conflict = [
        _msg("a", "numerical", +0.5, 1.0, "up"),
        _msg("b", "event",     -0.5, 1.0, "down"),
    ]
    coord = CoordinatorAgent(lambda_conflict=1.0, mu_risk=0.0,
                             p_max=1.0, signal_threshold=0.0)
    low = coord.aggregate(msgs_low_conflict)
    high = coord.aggregate(msgs_high_conflict)
    assert abs(low.position) > abs(high.position)
