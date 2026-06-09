"""Time-split out-of-sample evaluation for coordinator calibrator."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.coordinator_calibrator import CoordinatorCalibrator, CoordinatorCalibratorConfig, feature_frame
from src.eval.classification_metrics import classification_metrics
from src.eval.prediction_metrics import ic_score, prediction_metrics, rank_ic_score
from src.utils import ensure_dir, load_yaml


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


def _metrics(df: pd.DataFrame, pred_col: str) -> dict:
    y = df["target"].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    out = prediction_metrics(y, pred, groups=df["datetime"].to_numpy())
    mask = np.isfinite(y) & np.isfinite(pred) & (y != 0)
    if mask.any():
        out.update(classification_metrics((y[mask] > 0).astype(int), (pred[mask] > 0).astype(int)))
    out["ic_pooled"] = ic_score(y, pred)
    out["rank_ic_pooled"] = rank_ic_score(y, pred)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--agent-log", required=True)
    ap.add_argument("--split-date", default="2024-07-01")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    cc = cfg["agents"]["coordinator"].get("calibration", {}) or {}
    pred = pd.read_parquet(args.prediction)
    logs = pd.read_parquet(args.agent_log) if Path(args.agent_log).exists() else pd.DataFrame()
    pred["datetime"] = pd.to_datetime(pred["datetime"]).dt.normalize()
    feats = _agent_features(logs)
    if not feats.empty:
        pred = pred.merge(feats, on=["datetime", "instrument"], how="left")
    pred["abs_raw_score"] = pred["raw_score"].abs()
    pred["raw_x_no_conflict"] = pred["raw_score"] * (1.0 - pred["conflict"])
    pred["raw_x_no_risk"] = pred["raw_score"] * (1.0 - pred["risk"])
    pred = pred.replace([np.inf, -np.inf], np.nan).dropna(subset=["target", "final_score" if "final_score" in pred.columns else "y_pred"])
    if "final_score" not in pred.columns:
        pred["final_score"] = pred["y_pred"]
    split_date = pd.Timestamp(args.split_date)
    train = pred[pred["datetime"] < split_date].copy()
    test = pred[pred["datetime"] >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("empty train/test split for calibrator OOS")

    calibrator = CoordinatorCalibrator(CoordinatorCalibratorConfig(
        model_type=cc.get("model_type", "ridge"),
        target_mode=cc.get("target_mode", "return"),
        random_state=cc.get("random_state", 42),
        score_clip=cc.get("score_clip", 1.0),
    )).fit(feature_frame(train.to_dict("records")), train["target"].astype(float))
    test["calibrated_oos"] = calibrator.predict_score(feature_frame(test.to_dict("records")))
    result = {
        "split_date": str(split_date.date()),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "base": _metrics(test, "final_score"),
        "calibrated": _metrics(test, "calibrated_oos"),
    }
    out = Path(args.output)
    ensure_dir(out)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"n_train": result["n_train"], "n_test": result["n_test"], "base_ic": result["base"].get("ic"), "cal_ic": result["calibrated"].get("ic"), "base_acc": result["base"].get("direction_acc"), "cal_acc": result["calibrated"].get("direction_acc")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
