"""
Module: src/eval/agent_metrics.py

V2 (spec §7.3): Agent-process metrics

    - Agreement              (already in V1)
    - Conflict Score         (already in V1)
    - Veto Rate              (already in V1)
    - Event Precision@K      — among Top-K events selected by the Event Agent,
                               what fraction actually have |realised_ret| > floor.
    - Retrieval Hit@K        — among Top-K memory cases retrieved, what fraction
                               match the realised future direction of the query.
    - Lag Accuracy           — for events with a known realised dominant horizon,
                               does the lag classifier predict it correctly?
    - Reflection/Coordination Gain — performance lift from the coordinator vs.
                               the best single-agent baseline.

All metrics tolerate missing columns gracefully.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..agents.lag_classifier import derive_lag_label_from_realised


def _safe_mean(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.mean()) if not s.empty else float("nan")


def agent_process_metrics(agent_logs: pd.DataFrame) -> Dict[str, float]:
    if agent_logs is None or agent_logs.empty:
        return {k: float("nan") for k in
                ("agreement", "conflict", "veto_rate", "neutral_rate", "avg_confidence")}
    return {
        "agreement":      _safe_mean(agent_logs["agreement"]) if "agreement" in agent_logs else float("nan"),
        "conflict":       _safe_mean(agent_logs["conflict"])  if "conflict"  in agent_logs else float("nan"),
        "veto_rate":      float(agent_logs.get("veto", pd.Series(dtype=bool)).mean())
                           if "veto" in agent_logs else 0.0,
        "neutral_rate":   float((agent_logs.get("direction", pd.Series(dtype=str)) == "neutral").mean())
                           if "direction" in agent_logs else float("nan"),
        "avg_confidence": _safe_mean(agent_logs.get("confidence_mean", pd.Series(dtype=float)))
                           if "confidence_mean" in agent_logs else float("nan"),
    }


def event_precision_at_k(
    event_agent_logs: pd.DataFrame,
    realised_returns_per_event: pd.DataFrame,
    k: int = 5,
    noise_floor: float = 0.005,
) -> float:
    """`event_agent_logs` must contain columns
    [datetime, instrument, evidence_ids, score, confidence]
    where `evidence_ids` is the list of news_ids the Event Agent voted with.

    `realised_returns_per_event` must contain [news_id, realised_abs_ret] —
    typically derived from joining the event table with the price target
    column at horizon h.
    """
    if event_agent_logs is None or event_agent_logs.empty:
        return float("nan")
    rr = realised_returns_per_event.set_index("news_id")["realised_abs_ret"].to_dict()
    hits, total = 0, 0
    for _, row in event_agent_logs.iterrows():
        ids = row.get("evidence_ids", [])
        if not isinstance(ids, (list, tuple)):
            continue
        top_ids = list(ids)[:k]
        if not top_ids:
            continue
        for eid in top_ids:
            total += 1
            ret = rr.get(str(eid), np.nan)
            if pd.notna(ret) and abs(ret) >= noise_floor:
                hits += 1
    return float(hits / total) if total > 0 else float("nan")


def retrieval_hit_at_k(
    memory_agent_logs: pd.DataFrame,
    query_realised_returns: pd.DataFrame,
    case_realised_returns: pd.DataFrame,
    k: int = 5,
) -> float:
    """For each query event the Memory-Lag Agent fired on, compare the sign of
    its actual realised return with the *majority* realised-return sign of the
    Top-K retrieved cases.

    `memory_agent_logs` must contain [query_event_id, evidence_ids] columns.
    `query_realised_returns`: [news_id, realised_ret]
    `case_realised_returns`:  [event_id, realised_ret]
    """
    if memory_agent_logs is None or memory_agent_logs.empty:
        return float("nan")
    q_ret = query_realised_returns.set_index("news_id")["realised_ret"].to_dict()
    c_ret = case_realised_returns.set_index("event_id")["realised_ret"].to_dict()
    hits, total = 0, 0
    for _, row in memory_agent_logs.iterrows():
        q_id = row.get("query_event_id")
        if q_id is None:
            continue
        q = q_ret.get(str(q_id), np.nan)
        if not pd.notna(q):
            continue
        ids = row.get("evidence_ids", [])
        if not isinstance(ids, (list, tuple)) or not ids:
            continue
        rets = [c_ret.get(str(e), np.nan) for e in list(ids)[:k]]
        rets = [r for r in rets if pd.notna(r)]
        if not rets:
            continue
        majority_sign = np.sign(sum(np.sign(rets)))
        total += 1
        if majority_sign == np.sign(q) and majority_sign != 0:
            hits += 1
    return float(hits / total) if total > 0 else float("nan")


def lag_accuracy(
    predicted_labels: pd.Series,
    realised_returns_per_event: pd.DataFrame,
    horizons=(1, 3, 5, 10),
    noise_floor: float = 0.005,
) -> float:
    """Fraction of events for which `predicted_labels[i]` equals the dominant
    realised horizon derived from `realised_ret_<h>d` columns."""
    if predicted_labels is None or len(predicted_labels) == 0:
        return float("nan")
    rr = realised_returns_per_event.reset_index(drop=True)
    if "news_id" not in rr.columns:
        return float("nan")
    rr = rr.set_index("news_id")
    correct, total = 0, 0
    for news_id, pred in predicted_labels.items():
        if news_id not in rr.index:
            continue
        realised = {h: float(rr.loc[news_id].get(f"realised_ret_{h}d", np.nan))
                    for h in horizons}
        true_label = derive_lag_label_from_realised(realised, noise_floor=noise_floor)
        total += 1
        if str(pred) == true_label:
            correct += 1
    return float(correct / total) if total > 0 else float("nan")


def coordination_gain(
    coord_metric: float,
    best_single_metric: float,
    metric_name: str = "direction_acc",
) -> Dict[str, float]:
    """Gain of the coordinator over the best single-agent baseline (absolute &
    relative). Positive == coordinator wins."""
    if not (np.isfinite(coord_metric) and np.isfinite(best_single_metric)):
        return {f"{metric_name}_gain_abs": float("nan"),
                f"{metric_name}_gain_rel": float("nan")}
    abs_gain = float(coord_metric - best_single_metric)
    rel_gain = float(abs_gain / abs(best_single_metric)) if abs(best_single_metric) > 1e-9 else float("nan")
    return {f"{metric_name}_gain_abs": abs_gain, f"{metric_name}_gain_rel": rel_gain}
