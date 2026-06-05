"""
scripts/05_run_multi_agent.py

Run the full ELM-MA pipeline for a given horizon:
    NumericalAgent + EventAgent + MemoryLagAgent + RiskAgent  →  CoordinatorAgent

Outputs:
    outputs/predictions/elm_ma_h{H}.parquet   per-sample signals
    outputs/agent_logs/elm_ma_h{H}.parquet    structured per-sample agent messages
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.agents import (
    CoordinatorAgent,
    EventAgent,
    LagClassifier,
    MemoryLagAgent,
    NumericalAgent,
    RiskAgent,
)
from src.agents.numerical_agent import select_numerical_features
from src.communication.message_schema import AgentMessage
from src.llm.event_embedder import EventEmbedder
from src.memory.embedding_index import EmbeddingIndex
from src.models.lightgbm_model import LightGBMModel
from src.utils import (
    REGISTRY as LATENCY,
    dump_latency_records,
    ensure_dir, get_logger, load_yaml, save_parquet, set_global_seed, timed,
)

log = get_logger("scripts.05_run_multi_agent")


def _try_load_model(path: str) -> Optional[LightGBMModel]:
    p = Path(path)
    if not p.exists():
        log.warning("numerical model not found at %s; agent will use naive fallback", p)
        return None
    return LightGBMModel.load(str(p))


def _try_load_lag_classifier(path: Optional[str]) -> Optional[LagClassifier]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        log.info("lag classifier not found at %s; memory agent will fall back to V1 horizon prior", p)
        return None
    try:
        return LagClassifier.load(str(p))
    except Exception as exc:
        log.warning("failed to load lag classifier (%s); falling back to V1", exc)
        return None


def _try_load_embedder(path: Optional[str]) -> Optional[EventEmbedder]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return EventEmbedder.load(str(p))
    except Exception as exc:
        log.warning("failed to load event embedder (%s)", exc)
        return None


def _try_load_embedding_index(emb_path: Optional[str],
                              memory_bank: pd.DataFrame) -> Optional[EmbeddingIndex]:
    """Build a brute-force index aligned with memory_bank order by joining on news_id."""
    if not emb_path or memory_bank is None or memory_bank.empty:
        return None
    p = Path(emb_path)
    if not p.exists():
        return None
    try:
        emb_df = pd.read_parquet(p)
    except Exception as exc:
        log.warning("failed to read embeddings (%s)", exc)
        return None
    emb_df = emb_df.set_index("news_id")
    # Align row order with memory_bank["event_id"]
    aligned = []
    for eid in memory_bank["event_id"].astype(str):
        row = emb_df.loc[eid] if eid in emb_df.index else None
        if row is None:
            aligned.append(np.zeros(emb_df.shape[1] - 0, dtype=np.float32))
        else:
            aligned.append(row.values.astype(np.float32))
    matrix = np.stack(aligned, axis=0) if aligned else np.zeros((0, 0), dtype=np.float32)
    if matrix.size == 0:
        return None
    return EmbeddingIndex(matrix)


def _build_agents(agent_cfg: dict, horizon: int,
                  lag_classifier: Optional[LagClassifier] = None) -> tuple[dict, CoordinatorAgent]:
    agents = {}
    if agent_cfg["agents"]["numerical"]["enable"]:
        mp = agent_cfg["agents"]["numerical"]["model_path"].replace("h5", f"h{horizon}")
        model = _try_load_model(mp)
        agents["numerical"] = NumericalAgent(
            name="numerical", model=model,
            weight=agent_cfg["agents"]["numerical"]["weight"],
            fallback_to_naive=agent_cfg["agents"]["numerical"]["fallback_to_naive"],
        )
    if agent_cfg["agents"]["event"]["enable"]:
        ea = agent_cfg["agents"]["event"]
        agents["event"] = EventAgent(
            name="event", weight=ea["weight"],
            min_relevance=ea["min_relevance"],
            min_importance=ea["min_importance"],
            min_confidence=ea["min_confidence"],
        )
    if agent_cfg["agents"]["memory_lag"]["enable"]:
        ml = agent_cfg["agents"]["memory_lag"]
        agents["memory_lag"] = MemoryLagAgent(
            name="memory_lag", weight=ml["weight"],
            top_k=ml["top_k"], alpha=ml["alpha_event_sim"],
            beta=ml["beta_pattern_sim"], gamma=ml["gamma_state_sim"],
            horizon_days=horizon,
            lag_classifier=lag_classifier,
            use_predicted_horizon=lag_classifier is not None,
        )
    if agent_cfg["agents"]["risk"]["enable"]:
        ra = agent_cfg["agents"]["risk"]
        agents["risk"] = RiskAgent(
            name="risk", weight=ra["weight"],
            high_vol_pct=ra["high_vol_pct"],
            extreme_vol_pct=ra["extreme_vol_pct"],
            veto_drawdown=ra["veto_drawdown"],
        )
    cc = agent_cfg["agents"]["coordinator"]
    coord = CoordinatorAgent(
        lambda_conflict=cc["lambda_conflict"],
        mu_risk=cc["mu_risk"],
        p_max=cc["p_max"],
        signal_threshold=cc["signal_threshold"],
        mode=cc.get("mode", "conflict_aware"),
    )
    return agents, coord


def _pattern_vec(history: pd.DataFrame, window: int = 10) -> list[float]:
    if history.empty or len(history) < window:
        return [0.0] * window
    c = history["close"].astype(float).tail(window).to_numpy()
    return (c / c[0] - 1.0).tolist()


def _build_event_window_index(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-instrument sorted event table for memory-safe window lookup."""
    if events is None or events.empty:
        return {}
    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    ev["instrument"] = ev.get("stock_id", "").astype(str)
    idx: dict[str, pd.DataFrame] = {}
    for inst, g in ev.groupby("instrument", sort=False):
        idx[str(inst)] = g.sort_values("publish_date").reset_index(drop=True)
    return idx


def _events_in_window(event_idx: dict[str, pd.DataFrame], instrument: str,
                      sample_date: pd.Timestamp, window_days: int) -> pd.DataFrame:
    g = event_idx.get(str(instrument))
    if g is None or g.empty:
        return pd.DataFrame()
    lo = sample_date - pd.Timedelta(days=window_days)
    hi = sample_date
    # publish_date is sorted; use boolean mask on already-small per-stock frame.
    out = g[(g["publish_date"] >= lo) & (g["publish_date"] <= hi)].copy()
    if out.empty:
        return out
    out["sample_date"] = sample_date
    out["event_age_days"] = (sample_date - out["publish_date"]).dt.days.astype("Int32")
    return out


def _run_for_horizon(horizon: int, agent_cfg: dict, data_cfg: dict, seed: int = 42) -> dict:
    set_global_seed(seed)
    pf = data_cfg["paths"].get("price_features")
    feats_path = Path(pf) if pf else Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet"
    feats = pd.read_parquet(feats_path)
    feats["datetime"] = pd.to_datetime(feats["datetime"]).dt.normalize()

    events_path = Path(agent_cfg["paths"]["event_table"])
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    event_window_days = int(data_cfg.get("event_window_days", 7))
    event_idx = _build_event_window_index(events)

    bank_path = Path(agent_cfg["paths"]["memory_bank"])
    memory_bank = pd.read_parquet(bank_path) if bank_path.exists() else pd.DataFrame()

    # ----- V2 (spec §16.2): optional embedder + index + lag classifier -----
    v2_paths = agent_cfg.get("paths", {})
    embedder = _try_load_embedder(v2_paths.get("event_embedder"))
    embedding_index = _try_load_embedding_index(v2_paths.get("event_embeddings"), memory_bank)
    lag_classifier = _try_load_lag_classifier(v2_paths.get("lag_classifier"))
    if embedder is not None or embedding_index is not None or lag_classifier is not None:
        log.info("V2 artefacts active: embedder=%s index=%s lag_cls=%s",
                 embedder is not None, embedding_index is not None, lag_classifier is not None)
    # ---------------------------------------------------------------------

    feat_cols = select_numerical_features(list(feats.columns))
    target_col = f"target_ret_{horizon}d"
    if target_col not in feats.columns:
        raise ValueError(f"missing {target_col} in price_features.parquet")

    # restrict to the test period: dates strictly after val_end
    val_end = pd.Timestamp(data_cfg["train_val_test_split"]["val_end"])
    test_end = pd.Timestamp(data_cfg["train_val_test_split"]["test_end"])
    samples = feats[(feats["datetime"] > val_end) & (feats["datetime"] <= test_end)]
    samples = samples.dropna(subset=[target_col])
    log.info("running %d samples for horizon=%d", len(samples), horizon)

    agents, coord = _build_agents(agent_cfg, horizon, lag_classifier=lag_classifier)
    weights = {name: a.weight for name, a in agents.items()}

    pred_rows = []
    log_rows = []
    inst_history_cache: dict[str, pd.DataFrame] = {}

    for _, row in tqdm(samples.iterrows(), total=len(samples), desc=f"h={horizon}"):
        dt = row["datetime"]
        inst = row["instrument"]
        events_today = _events_in_window(event_idx, inst, dt, event_window_days)

        instrument_history = feats[(feats["instrument"] == inst) & (feats["datetime"] < dt)].tail(60)
        inst_history_cache[inst] = instrument_history

        context = {
            "sample_date":         dt,
            "feature_frame":       pd.DataFrame([row[feat_cols].to_dict()]),
            "events_today":        events_today,
            "memory_bank":         memory_bank,
            "instrument_history":  instrument_history,
            "query_pattern":       _pattern_vec(instrument_history),
            "query_state":         {
                "state_vol":   float(row.get("vol_20", 0.0) or 0.0),
                "state_rsi":   float(row.get("rsi", 50.0) or 50.0),
                "state_ret20": float(row.get("ret_20d", 0.0) or 0.0),
            },
            # V2 (spec §16.2) — present only when V2 artefacts loaded successfully.
            "event_embedder":  embedder,
            "embedding_index": embedding_index,
        }

        messages = []
        sample_dict = row.to_dict()
        # V3 (spec §16.3): record per-decision wall-clock latency.
        decision_cm = timed("multi_agent_decision", {"instrument": inst, "date": str(dt)})
        decision_cm.__enter__()
        for agent in agents.values():
            try:
                with timed(f"agent_{agent.name}"):
                    msg = agent.analyse(sample_dict, context)
            except Exception as exc:
                log.warning("agent %s failed: %s", agent.name, exc)
                msg = AgentMessage(
                    agent_name=agent.name, evidence_type=agent.evidence_type,
                    direction="neutral", score=0.0, confidence=0.0,
                    explanation=f"error: {exc}",
                )
            messages.append(msg)
            log_rows.append({
                "datetime": dt, "instrument": inst,
                "agent": msg.agent_name,
                "evidence_type": msg.evidence_type,
                "direction": msg.direction,
                "score": msg.score,
                "confidence": msg.confidence,
                "risk_level": msg.risk_level,
                "risk_score": msg.risk_score,
                "veto": msg.veto,
                "explanation": msg.explanation,
                "n_evidence": len(msg.evidence_ids),
            })

        with timed("coordinator_aggregate"):
            decision = coord.aggregate(messages, weights=weights)
        pred_rows.append({
            "datetime": dt, "instrument": inst,
            "y_pred": decision.final_score,
            "position": decision.position,
            "direction_pred": decision.direction,
            "raw_score": decision.raw_score,
            "conflict": decision.conflict,
            "risk": decision.risk,
            "agreement": decision.agreement,
            "veto": decision.veto,
            "target": float(row[target_col]),
            "direction_true": "up" if row[target_col] > 0 else ("down" if row[target_col] < 0 else "neutral"),
        })
        # close the per-decision wall-clock timer
        decision_cm.__exit__(None, None, None)

    pred_df = pd.DataFrame(pred_rows)
    log_df  = pd.DataFrame(log_rows)
    out_pred = Path(agent_cfg["paths"]["predictions"]) / f"elm_ma_h{horizon}.parquet"
    out_log  = Path(agent_cfg["paths"]["agent_logs"])  / f"elm_ma_h{horizon}.parquet"
    save_parquet(pred_df, out_pred)
    # V3: dump per-stage latency summary alongside predictions.
    latency_path = Path("outputs/metrics") / f"latency_elm_ma_h{horizon}.json"
    ensure_dir(latency_path)
    dump_latency_records(str(latency_path))
    log.info("latency records → %s (%d entries across %d stages)",
             latency_path, len(LATENCY.records), len(LATENCY.summary()))
    save_parquet(log_df,  out_log)
    log.info("wrote %d predictions → %s", len(pred_df), out_pred)
    return {"predictions": str(out_pred), "agent_logs": str(out_log), "n_samples": len(pred_df)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    agent_cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    _run_for_horizon(args.horizon, agent_cfg, data_cfg, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
