"""Train a validation-time calibrator for the conflict-aware coordinator."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.coordinator_calibrator import CoordinatorCalibrator, CoordinatorCalibratorConfig, feature_frame
from src.eval.prediction_metrics import ic_score, rank_ic_score
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.15_train_coordinator_calibrator")


def _agent_features(agent_log: pd.DataFrame) -> pd.DataFrame:
    if agent_log.empty:
        return pd.DataFrame()
    df = agent_log.copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    rows = []
    for (dt, inst), g in df.groupby(["datetime", "instrument"], sort=False):
        row = {"datetime": dt, "instrument": inst}
        for _, msg in g.iterrows():
            et = str(msg.get("evidence_type", msg.get("agent", "")))
            if et == "numerical":
                row["numerical_score"] = float(msg.get("score", 0.0) or 0.0)
                row["numerical_confidence"] = float(msg.get("confidence", 0.0) or 0.0)
            elif et == "event":
                row["event_score"] = float(msg.get("score", 0.0) or 0.0)
                row["event_confidence"] = float(msg.get("confidence", 0.0) or 0.0)
            elif et == "memory":
                row["memory_score"] = float(msg.get("score", 0.0) or 0.0)
                row["memory_confidence"] = float(msg.get("confidence", 0.0) or 0.0)
                row["memory_causal_validity"] = float(msg.get("memory_causal_column_mean_validity", 0.0) or 0.0)
                row["memory_causal_confidence"] = float(msg.get("memory_causal_column_mean_confidence", 0.0) or 0.0)
                row["memory_causal_balance_after"] = float(msg.get("memory_causal_column_mean_balance_after", 0.0) or 0.0)
                row["memory_causal_propensity_overlap"] = float(msg.get("memory_causal_column_mean_propensity_overlap", 0.0) or 0.0)
                row["memory_x_causal_validity"] = row["memory_score"] * row["memory_causal_validity"]
            elif et == "risk":
                row["risk_score"] = float(msg.get("risk_score", 0.0) or 0.0)
        row["n_agents"] = float(len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def _calibration_bins(pred: pd.Series, target: pd.Series, n_bins: int = 5) -> list[dict]:
    df = pd.DataFrame({"pred": pred.astype(float), "target": target.astype(float)}).dropna()
    if df.empty:
        return []
    try:
        df["bin"] = pd.qcut(df["pred"], q=min(n_bins, len(df)), duplicates="drop")
    except ValueError:
        return []
    out = []
    for b, g in df.groupby("bin", observed=True):
        out.append({
            "bin": str(b),
            "n": int(len(g)),
            "pred_mean": float(g["pred"].mean()),
            "target_mean": float(g["target"].mean()),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--agent-log", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--metrics-out", default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    cc = cfg["agents"]["coordinator"].get("calibration", {}) or {}
    pred = pd.read_parquet(args.prediction)
    logs = pd.read_parquet(args.agent_log) if Path(args.agent_log).exists() else pd.DataFrame()
    pred["datetime"] = pd.to_datetime(pred["datetime"]).dt.normalize()
    agent_feats = _agent_features(logs)
    if not agent_feats.empty:
        pred = pred.merge(agent_feats, on=["datetime", "instrument"], how="left")

    pred["abs_raw_score"] = pred["raw_score"].abs()
    pred["raw_x_no_conflict"] = pred["raw_score"] * (1.0 - pred["conflict"])
    pred["raw_x_no_risk"] = pred["raw_score"] * (1.0 - pred["risk"])
    X = feature_frame(pred.to_dict("records"))
    if "target" not in pred.columns:
        raise ValueError("prediction parquet must include target column")
    y = pred["target"].astype(float)

    calibrator = CoordinatorCalibrator(CoordinatorCalibratorConfig(
        model_type=cc.get("model_type", "ridge"),
        target_mode=cc.get("target_mode", "return"),
        random_state=cc.get("random_state", 42),
        score_clip=cc.get("score_clip", 1.0),
    )).fit(X, y)
    fitted = pd.Series(calibrator.predict_score(X), index=pred.index)
    direction_true = y > 0
    direction_pred = fitted > 0
    metrics = {
        "n_samples": int(len(pred)),
        "horizon": int(args.horizon),
        "target_mode": calibrator.config.target_mode,
        "model_type": calibrator.config.model_type,
        "date_start": str(pred["datetime"].min()) if len(pred) else None,
        "date_end": str(pred["datetime"].max()) if len(pred) else None,
        "direction_accuracy": float((direction_true == direction_pred).mean()) if len(pred) else float("nan"),
        "ic": ic_score(y.to_numpy(dtype=float), fitted.to_numpy(dtype=float)),
        "rank_ic": rank_ic_score(y.to_numpy(dtype=float), fitted.to_numpy(dtype=float)),
        "calibration_bins": _calibration_bins(fitted, y),
    }

    out = args.output or str(cc.get("model_path", f"outputs/models/coordinator_calibrator_h{args.horizon}.joblib")).format(horizon=args.horizon)
    calibrator.save(out)
    metrics_out = args.metrics_out or f"outputs/metrics/coordinator_calibrator_h{args.horizon}.json"
    ensure_dir(metrics_out)
    Path(metrics_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("coordinator calibrator saved → %s", out)
    log.info("metrics saved → %s", metrics_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
