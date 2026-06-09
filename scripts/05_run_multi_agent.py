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
from src.agents.coordinator_calibrator import CoordinatorCalibrator
from src.agents.numerical_agent import select_numerical_features
from src.communication.message_schema import AgentMessage
from src.data.align_events_to_prices import add_event_available_date
from src.data.trading_calendar import InstrumentCalendarIndex, TradingCalendar, build_calendar_from_frames
from src.llm.event_embedder import EventEmbedder
from src.memory.embedding_index import EmbeddingIndex
from src.memory.retrieve_cases import MemoryScoringConfig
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


def _try_load_coordinator_calibrator(path: Optional[str]) -> Optional[CoordinatorCalibrator]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return CoordinatorCalibrator.load(str(p))
    except Exception as exc:
        log.warning("failed to load coordinator calibrator (%s)", exc)
        return None


def _try_load_embedding_index(emb_path: Optional[str],
                              memory_bank: pd.DataFrame,
                              device: str = "cpu") -> Optional[EmbeddingIndex]:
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
    if "news_id" not in emb_df.columns:
        log.warning("event embeddings lack news_id column")
        return None
    emb_df = emb_df.set_index("news_id")
    emb_cols = list(emb_df.columns)
    aligned_df = emb_df.reindex(memory_bank["event_id"].astype(str))[emb_cols].fillna(0.0)
    matrix = aligned_df.to_numpy(dtype=np.float32)
    if matrix.size == 0:
        return None
    index = EmbeddingIndex(matrix, device=device)
    log.info("embedding index loaded: n=%d dim=%d device=%s", index.n, index.dim, index.device)
    return index


def _memory_scoring_config(ml: dict) -> MemoryScoringConfig:
    td = ml.get("time_decay", {}) or {}
    ctx = ml.get("context", {}) or {}
    out = ml.get("outcome_aggregation", {}) or {}
    return MemoryScoringConfig(
        alpha_event_sim=ml.get("alpha_event_sim", 0.5),
        beta_pattern_sim=ml.get("beta_pattern_sim", 0.3),
        gamma_state_sim=ml.get("gamma_state_sim", 0.2),
        time_decay_enable=td.get("enable", False),
        time_decay_half_life_days=td.get("half_life_days", 180.0),
        enable_sector=ctx.get("enable_sector", False),
        sector_match_bonus=ctx.get("sector_match_bonus", 0.10),
        sector_mismatch_penalty=ctx.get("sector_mismatch_penalty", 0.05),
        require_same_sector=ctx.get("require_same_sector", False),
        enable_regime=ctx.get("enable_regime", False),
        regime_match_bonus=ctx.get("regime_match_bonus", 0.10),
        regime_mismatch_penalty=ctx.get("regime_mismatch_penalty", 0.05),
        require_same_regime=ctx.get("require_same_regime", False),
        outcome_method=out.get("method", "weighted_robust"),
        outcome_weight_power=out.get("outcome_weight_power", 1.0),
        min_effect_abs_return=out.get("min_effect_abs_return", 0.001),
        dispersion_penalty=out.get("dispersion_penalty", 0.25),
        causal_enable=out.get("causal_enable", False),
        causal_use_effect_column=out.get("causal_use_effect_column", True),
        causal_control_top_k=out.get("causal_control_top_k", 50),
        causal_treatment_event_sim_min=out.get("causal_treatment_event_sim_min", 0.5),
        causal_control_event_sim_max=out.get("causal_control_event_sim_max", 0.35),
        causal_min_controls=out.get("causal_min_controls", 5),
        causal_shrinkage=out.get("causal_shrinkage", 0.35),
        causal_balance_penalty=out.get("causal_balance_penalty", 0.50),
    )


def _build_agents(agent_cfg: dict, horizon: int,
                  lag_classifier: Optional[LagClassifier] = None,
                  use_lag_classifier: bool = True) -> tuple[dict, CoordinatorAgent]:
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
            use_evidence_coverage=ea.get("use_evidence_coverage", False),
            evidence_coverage_weight=ea.get("evidence_coverage_weight", 0.5),
        )
    if agent_cfg["agents"]["memory_lag"]["enable"]:
        ml = agent_cfg["agents"]["memory_lag"]
        agents["memory_lag"] = MemoryLagAgent(
            name="memory_lag", weight=ml["weight"],
            top_k=ml["top_k"], alpha=ml["alpha_event_sim"],
            beta=ml["beta_pattern_sim"], gamma=ml["gamma_state_sim"],
            horizon_days=horizon,
            lag_classifier=lag_classifier if use_lag_classifier else None,
            use_predicted_horizon=use_lag_classifier and lag_classifier is not None,
            scoring_config=_memory_scoring_config(ml),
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
    cal_cfg = cc.get("calibration", {}) or {}
    calibrator = None
    if cal_cfg.get("enable", False):
        cal_path = str(cal_cfg.get("model_path", "")).format(horizon=horizon)
        calibrator = _try_load_coordinator_calibrator(cal_path)
        if calibrator is None and not cal_cfg.get("fallback_to_formula", True):
            raise FileNotFoundError(f"coordinator calibrator not found: {cal_path}")
    coord = CoordinatorAgent(
        lambda_conflict=cc["lambda_conflict"],
        mu_risk=cc["mu_risk"],
        p_max=cc["p_max"],
        signal_threshold=cc["signal_threshold"],
        mode=cc.get("mode", "conflict_aware"),
        calibrator=calibrator,
        calibration_mode=cal_cfg.get("calibration_mode", "replace"),
    )
    return agents, coord


def _pattern_vec(history: pd.DataFrame, window: int = 10) -> list[float]:
    if history.empty or len(history) < window:
        return [0.0] * window
    c = history["close"].astype(float).tail(window).to_numpy()
    return (c / c[0] - 1.0).tolist()


def _build_event_window_index(events: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Per-instrument sorted event table for memory-safe window lookup."""
    if events is None or events.empty:
        return {}
    ev = events.copy()
    ev["publish_time"] = pd.to_datetime(ev["publish_time"], errors="coerce")
    ev = ev.dropna(subset=["publish_time"])
    ev["publish_date"] = ev["publish_time"].dt.normalize()
    if "event_available_date" not in ev.columns:
        ev["event_available_date"] = ev["publish_date"]
    ev["event_available_date"] = pd.to_datetime(ev["event_available_date"], errors="coerce").dt.normalize()
    ev = ev.dropna(subset=["event_available_date"])
    ev["instrument"] = ev.get("stock_id", "").astype(str)
    idx: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for inst, g in ev.groupby("instrument", sort=False):
        sg = g.sort_values("event_available_date").reset_index(drop=True)
        dates = sg["event_available_date"].to_numpy(dtype="datetime64[ns]")
        idx[str(inst)] = (sg, dates)
    return idx


def _events_in_window(event_idx: dict[str, tuple[pd.DataFrame, np.ndarray]], instrument: str,
                      sample_date: pd.Timestamp, window_days: int,
                      calendar: TradingCalendar,
                      instrument_calendar: InstrumentCalendarIndex) -> pd.DataFrame:
    entry = event_idx.get(str(instrument))
    if entry is None:
        return pd.DataFrame()
    g, dates = entry
    if g.empty:
        return pd.DataFrame()
    window_start = calendar.window_start(sample_date, window_days)
    if pd.isna(window_start):
        return pd.DataFrame()
    lo = np.datetime64(window_start, "ns")
    hi = np.datetime64(sample_date, "ns")
    left = int(np.searchsorted(dates, lo, side="left"))
    right = int(np.searchsorted(dates, hi, side="right"))
    if right <= left:
        return pd.DataFrame()
    out = g.iloc[left:right].copy()
    out["sample_date"] = sample_date
    out["event_age_days"] = (sample_date - out["event_available_date"]).dt.days.astype("Int32")
    out["event_age_sessions"] = [
        instrument_calendar.session_distance(str(instrument), d, sample_date)
        for d in out["event_available_date"]
    ]
    out["event_age_sessions"] = pd.Series(out["event_age_sessions"], index=out.index, dtype="Int32")
    return out


def _build_history_index(feats: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    idx: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for inst, g in feats.groupby("instrument", sort=False):
        sg = g.sort_values("datetime").reset_index(drop=True)
        idx[str(inst)] = (sg, sg["datetime"].to_numpy(dtype="datetime64[ns]"))
    return idx


def _history_before(history_idx: dict[str, tuple[pd.DataFrame, np.ndarray]], instrument: str,
                    sample_date: pd.Timestamp, instrument_calendar: InstrumentCalendarIndex,
                    rows: int = 60) -> pd.DataFrame:
    entry = history_idx.get(str(instrument))
    if entry is None:
        return pd.DataFrame()
    g, _dates = entry
    window = instrument_calendar.window_slice(str(instrument), sample_date, rows)
    if window is None:
        return pd.DataFrame()
    return g.iloc[window]


def _parse_int_list(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _build_sector_lookup(memory_bank: pd.DataFrame) -> dict[str, str]:
    if memory_bank is None or memory_bank.empty or "sector" not in memory_bank.columns:
        return {}
    tmp = memory_bank[["instrument", "sector"]].dropna().drop_duplicates("instrument", keep="last")
    return dict(zip(tmp["instrument"].astype(str), tmp["sector"].astype(str)))


def _build_regime_lookup(feats: pd.DataFrame) -> dict[pd.Timestamp, str]:
    if "market_regime" not in feats.columns:
        return {}
    tmp = feats[["datetime", "market_regime"]].dropna().drop_duplicates("datetime", keep="last")
    return {pd.Timestamp(d).normalize(): str(r) for d, r in zip(tmp["datetime"], tmp["market_regime"])}


def _query_context(row_dict: dict, sector_lookup: dict[str, str], regime_lookup: dict[pd.Timestamp, str]) -> dict[str, str]:
    inst = str(row_dict.get("instrument", ""))
    dt = pd.Timestamp(row_dict.get("datetime")).normalize()
    return {
        "sector": str(row_dict.get("sector") or sector_lookup.get(inst, "unknown")),
        "market_regime": str(row_dict.get("market_regime") or regime_lookup.get(dt, "unknown")),
    }


def _key_frame(df: pd.DataFrame) -> set[tuple[str, str]]:
    if df.empty or "datetime" not in df.columns or "instrument" not in df.columns:
        return set()
    dates = pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d")
    return set(zip(dates, df["instrument"].astype(str)))


def _load_done_keys(final_path: Path, chunk_dir: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if final_path.exists():
        done.update(_key_frame(pd.read_parquet(final_path, columns=["datetime", "instrument"])))
    if chunk_dir.exists():
        for p in sorted(chunk_dir.glob("part_*.parquet")):
            done.update(_key_frame(pd.read_parquet(p, columns=["datetime", "instrument"])))
    return done


def _merge_chunks(chunk_dir: Path, final_path: Path, existing_path: Path | None = None,
                  chunk_paths: list[Path] | None = None) -> pd.DataFrame:
    frames = []
    if existing_path is not None and existing_path.exists():
        frames.append(pd.read_parquet(existing_path))
    paths = chunk_paths if chunk_paths is not None else sorted(chunk_dir.glob("part_*.parquet")) if chunk_dir.exists() else []
    frames.extend(pd.read_parquet(p) for p in paths)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if "datetime" in out.columns and "instrument" in out.columns:
        out["datetime"] = pd.to_datetime(out["datetime"])
        out = out.drop_duplicates(subset=["datetime", "instrument"], keep="last")
        out = out.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    save_parquet(out, final_path)
    return out


def _run_for_horizon(horizon: int, agent_cfg: dict, data_cfg: dict, seed: int = 42,
                     feats: pd.DataFrame | None = None,
                     events: pd.DataFrame | None = None,
                     memory_bank: pd.DataFrame | None = None,
                     embedder: Optional[EventEmbedder] = None,
                     embedding_index: Optional[EmbeddingIndex] = None,
                     lag_classifier: Optional[LagClassifier] = None,
                     chunk_size: int = 0,
                     resume: bool = False,
                     skip_existing: bool = False,
                     limit: int | None = None,
                     start_date: str | None = None,
                     end_date: str | None = None,
                     no_agent_logs: bool = False,
                     output_suffix: str = "",
                     fast_memory: bool = False) -> dict:
    set_global_seed(seed)
    LATENCY.reset()
    if feats is None:
        pf = data_cfg["paths"].get("price_features")
        feats_path = Path(pf) if pf else Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet"
        feats = pd.read_parquet(feats_path)
    feats = feats.copy()
    feats["datetime"] = pd.to_datetime(feats["datetime"]).dt.normalize()

    if events is None:
        events_path = Path(agent_cfg["paths"]["event_table"])
        events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    event_window_days = int(data_cfg.get("event_window_sessions", data_cfg.get("event_window_days", 7)))
    calendar, instrument_calendar = build_calendar_from_frames(feats)
    cal_cfg = data_cfg.get("calendar", {}) or {}
    max_event_lag_sessions = cal_cfg.get("max_event_lag_sessions", 10)
    if events is not None and not events.empty:
        events = add_event_available_date(
            events,
            feats,
            max_lag_sessions=max_event_lag_sessions,
            calendar=calendar,
            instrument_calendar=instrument_calendar,
        )
    event_idx = _build_event_window_index(events)
    history_idx = _build_history_index(feats)
    regime_lookup = _build_regime_lookup(feats)

    if memory_bank is None:
        bank_path = Path(agent_cfg["paths"]["memory_bank"])
        memory_bank = pd.read_parquet(bank_path) if bank_path.exists() else pd.DataFrame()
    memory_publish_ns = None
    if memory_bank is not None and not memory_bank.empty:
        memory_date_col = "event_available_date" if "event_available_date" in memory_bank.columns else "publish_date"
        if memory_date_col in memory_bank.columns:
            memory_publish_ns = pd.to_datetime(memory_bank[memory_date_col]).to_numpy(dtype="datetime64[ns]")
    sector_lookup = _build_sector_lookup(memory_bank)

    v2_paths = agent_cfg.get("paths", {})
    if embedder is None:
        embedder = _try_load_embedder(v2_paths.get("event_embedder"))
    if embedding_index is None:
        embedding_index = _try_load_embedding_index(
            v2_paths.get("event_embeddings"), memory_bank,
            device=v2_paths.get("embedding_index_device", "cpu"),
        )
    if lag_classifier is None:
        lag_classifier = _try_load_lag_classifier(v2_paths.get("lag_classifier"))
    if embedder is not None or embedding_index is not None or lag_classifier is not None:
        log.info("V2 artefacts active: embedder=%s index=%s lag_cls=%s",
                 embedder is not None, embedding_index is not None, lag_classifier is not None)

    suffix = f"_{output_suffix}" if output_suffix else ""
    out_pred = Path(agent_cfg["paths"]["predictions"]) / f"elm_ma_h{horizon}{suffix}.parquet"
    out_log = Path(agent_cfg["paths"]["agent_logs"]) / f"elm_ma_h{horizon}{suffix}.parquet"
    pred_chunk_dir = Path(agent_cfg["paths"]["predictions"]) / "chunks" / f"elm_ma_h{horizon}{suffix}"
    log_chunk_dir = Path(agent_cfg["paths"]["agent_logs"]) / "chunks" / f"elm_ma_h{horizon}{suffix}"
    if skip_existing and out_pred.exists() and (no_agent_logs or out_log.exists()):
        log.info("skip existing elm_ma_h%d%s", horizon, suffix)
        return {"predictions": str(out_pred), "agent_logs": str(out_log), "n_samples": 0}
    done_keys = _load_done_keys(out_pred, pred_chunk_dir) if resume else set()

    feat_cols = select_numerical_features(list(feats.columns))
    target_col = f"target_ret_{horizon}d"
    if target_col not in feats.columns:
        raise ValueError(f"missing {target_col} in price_features.parquet")

    val_end = pd.Timestamp(data_cfg["train_val_test_split"]["val_end"])
    test_end = pd.Timestamp(data_cfg["train_val_test_split"]["test_end"])
    samples = feats[(feats["datetime"] > val_end) & (feats["datetime"] <= test_end)]
    if start_date:
        samples = samples[samples["datetime"] >= pd.Timestamp(start_date)]
    if end_date:
        samples = samples[samples["datetime"] <= pd.Timestamp(end_date)]
    samples = samples.dropna(subset=[target_col]).sort_values(["datetime", "instrument"])
    if done_keys:
        key_dates = samples["datetime"].dt.strftime("%Y-%m-%d")
        keys = list(zip(key_dates, samples["instrument"].astype(str)))
        samples = samples[[k not in done_keys for k in keys]]
    if limit is not None:
        samples = samples.head(limit)
    log.info("running %d samples for horizon=%d", len(samples), horizon)

    agents, coord = _build_agents(
        agent_cfg, horizon,
        lag_classifier=lag_classifier,
        use_lag_classifier=not fast_memory,
    )
    weights = {name: a.weight for name, a in agents.items()}

    pred_rows = []
    log_rows = []
    chunk_idx = len(list(pred_chunk_dir.glob("part_*.parquet"))) if resume and pred_chunk_dir.exists() else 0
    written_pred_chunks: list[Path] = []
    written_log_chunks: list[Path] = []

    def flush_chunks(force: bool = False) -> None:
        nonlocal pred_rows, log_rows, chunk_idx
        if chunk_size <= 0 or not pred_rows:
            return
        if not force and len(pred_rows) < chunk_size:
            return
        pred_path = pred_chunk_dir / f"part_{chunk_idx:05d}.parquet"
        save_parquet(pd.DataFrame(pred_rows), pred_path)
        written_pred_chunks.append(pred_path)
        if not no_agent_logs and log_rows:
            log_path = log_chunk_dir / f"part_{chunk_idx:05d}.parquet"
            save_parquet(pd.DataFrame(log_rows), log_path)
            written_log_chunks.append(log_path)
        chunk_idx += 1
        pred_rows = []
        log_rows = []

    sample_columns = list(samples.columns)
    for values in tqdm(samples.itertuples(index=False, name=None), total=len(samples), desc=f"h={horizon}"):
        row_dict = dict(zip(sample_columns, values))
        dt = row_dict["datetime"]
        inst = row_dict["instrument"]
        events_today = _events_in_window(event_idx, inst, dt, event_window_days, calendar, instrument_calendar)
        instrument_history = _history_before(history_idx, inst, dt, instrument_calendar)
        context = {
            "sample_date":         dt,
            "feature_frame":       pd.DataFrame([{c: row_dict.get(c) for c in feat_cols}]),
            "events_today":        events_today,
            "memory_bank":         memory_bank,
            "memory_publish_ns":   memory_publish_ns,
            "instrument_history":  instrument_history,
            "query_pattern":       _pattern_vec(instrument_history),
            "query_state":         {
                "state_vol":   float(row_dict.get("vol_20", 0.0) or 0.0),
                "state_rsi":   float(row_dict.get("rsi", 50.0) or 50.0),
                "state_ret20": float(row_dict.get("ret_20d", 0.0) or 0.0),
            },
            "query_context":       _query_context(row_dict, sector_lookup, regime_lookup),
            "event_embedder":  embedder,
            "embedding_index": embedding_index,
        }

        messages = []
        decision_cm = timed("multi_agent_decision", {"instrument": inst, "date": str(dt)})
        decision_cm.__enter__()
        for agent in agents.values():
            try:
                with timed(f"agent_{agent.name}"):
                    msg = agent.analyse(row_dict, context)
            except Exception as exc:
                log.warning("agent %s failed: %s: %r", agent.name, type(exc).__name__, exc)
                msg = AgentMessage(
                    agent_name=agent.name, evidence_type=agent.evidence_type,
                    direction="neutral", score=0.0, confidence=0.0,
                    explanation=f"error: {exc}",
                )
            messages.append(msg)
            if not no_agent_logs:
                row_log = {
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
                }
                for mk, mv in (msg.metadata or {}).items():
                    if isinstance(mv, (str, int, float, bool)) or mv is None:
                        row_log[mk] = mv
                log_rows.append(row_log)

        with timed("coordinator_aggregate"):
            decision = coord.aggregate(messages, weights=weights)
        target = float(row_dict[target_col])
        pred_rows.append({
            "datetime": dt, "instrument": inst,
            "y_pred": decision.final_score,
            "position": decision.position,
            "direction_pred": decision.direction,
            "raw_score": decision.raw_score,
            "conflict": decision.conflict,
            "risk": decision.risk,
            "agreement": decision.agreement,
            "calibrated_score": decision.calibrated_score,
            "calibration_used": decision.calibration_used,
            "veto": decision.veto,
            "target": target,
            "direction_true": "up" if target > 0 else ("down" if target < 0 else "neutral"),
        })
        decision_cm.__exit__(None, None, None)
        flush_chunks()

    flush_chunks(force=True)
    if chunk_size > 0:
        merge_pred_chunks = None if resume else written_pred_chunks
        pred_df = _merge_chunks(pred_chunk_dir, out_pred,
                                existing_path=out_pred if resume else None,
                                chunk_paths=merge_pred_chunks)
    else:
        pred_df = pd.DataFrame(pred_rows)
        if resume and out_pred.exists():
            old_pred = pd.read_parquet(out_pred)
            pred_df = pd.concat([old_pred, pred_df], ignore_index=True)
            pred_df["datetime"] = pd.to_datetime(pred_df["datetime"])
            pred_df = pred_df.drop_duplicates(subset=["datetime", "instrument"], keep="last")
            pred_df = pred_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)
        save_parquet(pred_df, out_pred)
    if not no_agent_logs:
        if chunk_size > 0:
            merge_log_chunks = None if resume else written_log_chunks
            _merge_chunks(log_chunk_dir, out_log,
                          existing_path=out_log if resume else None,
                          chunk_paths=merge_log_chunks)
        else:
            log_df = pd.DataFrame(log_rows)
            if resume and out_log.exists():
                old_log = pd.read_parquet(out_log)
                log_df = pd.concat([old_log, log_df], ignore_index=True)
            save_parquet(log_df, out_log)
    latency_path = Path("outputs/metrics") / f"latency_elm_ma_h{horizon}{suffix}.json"
    ensure_dir(latency_path)
    dump_latency_records(str(latency_path))
    log.info("latency records → %s (%d entries across %d stages)",
             latency_path, len(LATENCY.records), len(LATENCY.summary()))
    log.info("wrote %d predictions → %s", len(pred_df), out_pred)
    return {"predictions": str(out_pred), "agent_logs": str(out_log), "n_samples": len(pred_df)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--horizons", default=None, help="comma-separated horizons")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--no-agent-logs", action="store_true")
    ap.add_argument("--output-suffix", default="")
    ap.add_argument("--fast-memory", action="store_true",
                    help="skip per-sample lag classifier prediction while keeping memory retrieval")
    args = ap.parse_args()
    agent_cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    pf = data_cfg["paths"].get("price_features")
    feats_path = Path(pf) if pf else Path(data_cfg["paths"]["processed_dir"]) / "price_features.parquet"
    feats = pd.read_parquet(feats_path)
    events_path = Path(agent_cfg["paths"]["event_table"])
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    bank_path = Path(agent_cfg["paths"]["memory_bank"])
    memory_bank = pd.read_parquet(bank_path) if bank_path.exists() else pd.DataFrame()
    v2_paths = agent_cfg.get("paths", {})
    embedder = _try_load_embedder(v2_paths.get("event_embedder"))
    embedding_index = _try_load_embedding_index(
        v2_paths.get("event_embeddings"), memory_bank,
        device=v2_paths.get("embedding_index_device", "cpu"),
    )
    lag_classifier = _try_load_lag_classifier(v2_paths.get("lag_classifier"))

    horizons = _parse_int_list(args.horizons) or [args.horizon]
    for horizon in horizons:
        _run_for_horizon(
            horizon, agent_cfg, data_cfg, seed=args.seed,
            feats=feats, events=events, memory_bank=memory_bank,
            embedder=embedder, embedding_index=embedding_index,
            lag_classifier=lag_classifier,
            chunk_size=args.chunk_size, resume=args.resume,
            skip_existing=args.skip_existing, limit=args.limit,
            start_date=args.start_date, end_date=args.end_date,
            no_agent_logs=args.no_agent_logs, output_suffix=args.output_suffix,
            fast_memory=args.fast_memory,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
