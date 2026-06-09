"""Evaluate prediction quality by causal-memory validity slices."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.classification_metrics import classification_metrics
from src.eval.prediction_metrics import prediction_metrics
from src.utils import ensure_dir


def _load_memory_validity(agent_log: str, horizon: int) -> pd.DataFrame:
    logs = pd.read_parquet(agent_log)
    logs["datetime"] = pd.to_datetime(logs["datetime"]).dt.normalize()
    mem = logs[logs["evidence_type"].eq("memory") | logs["agent"].eq("memory_lag")].copy()
    if mem.empty:
        return pd.DataFrame(columns=["datetime", "instrument", "causal_validity"])
    candidates = [
        "memory_causal_column_mean_validity",
        f"memory_causal_validity_{horizon}d",
        "causal_validity",
    ]
    val_col = next((c for c in candidates if c in mem.columns), None)
    if val_col is None:
        mem["causal_validity"] = 0.0
    else:
        mem["causal_validity"] = pd.to_numeric(mem[val_col], errors="coerce").fillna(0.0)
    keep = ["datetime", "instrument", "causal_validity"]
    for c in ["memory_causal_column_mean_balance_after", "memory_causal_column_mean_propensity_overlap", "memory_causal_column_mean_confidence"]:
        if c in mem.columns:
            keep.append(c)
    return mem[keep].drop_duplicates(["datetime", "instrument"], keep="last")


def _slice_metrics(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"slice": name, "n": 0}
    y = df["target"].to_numpy(dtype=float)
    pred = df["y_pred"].to_numpy(dtype=float)
    out = {"slice": name, "n": int(len(df)), "coverage": float(len(df) / max(int(df.attrs.get("n_total", len(df))), 1))}
    out.update(prediction_metrics(y, pred, groups=df["datetime"].to_numpy()))
    mask = np.isfinite(y) & np.isfinite(pred) & (y != 0)
    if mask.any():
        out.update(classification_metrics((y[mask] > 0).astype(int), (pred[mask] > 0).astype(int)))
    out["mean_validity"] = float(df["causal_validity"].mean()) if "causal_validity" in df else 0.0
    return out


def evaluate_slices(prediction: str, agent_log: str, horizon: int) -> pd.DataFrame:
    pred = pd.read_parquet(prediction)
    pred["datetime"] = pd.to_datetime(pred["datetime"]).dt.normalize()
    if "target" not in pred.columns:
        target_col = f"target_ret_{horizon}d"
        if target_col in pred.columns:
            pred = pred.rename(columns={target_col: "target"})
        else:
            raise ValueError("prediction parquet lacks target")
    validity = _load_memory_validity(agent_log, horizon)
    df = pred.merge(validity, on=["datetime", "instrument"], how="left")
    df["causal_validity"] = pd.to_numeric(df["causal_validity"], errors="coerce").fillna(0.0)
    n_total = len(df)
    rows = []
    df.attrs["n_total"] = n_total
    rows.append(_slice_metrics(df, "all"))
    positives = df[df["causal_validity"] > 0].copy()
    positives.attrs["n_total"] = n_total
    rows.append(_slice_metrics(positives, "validity_positive"))
    if not positives.empty:
        try:
            bins = pd.qcut(positives["causal_validity"], q=4, labels=["q1_low", "q2", "q3", "q4_high"], duplicates="drop")
            positives = positives.assign(validity_bin=bins.astype(str))
            for b, g in positives.groupby("validity_bin", sort=True):
                g = g.copy(); g.attrs["n_total"] = n_total
                rows.append(_slice_metrics(g, str(b)))
        except ValueError:
            pass
        for q in [0.75, 0.9, 0.95]:
            thr = float(positives["causal_validity"].quantile(q))
            g = df[df["causal_validity"] >= thr].copy(); g.attrs["n_total"] = n_total
            rows.append(_slice_metrics(g, f"top_{int((1-q)*100)}pct"))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--agent-log", required=True)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--output", required=True)
    ap.add_argument("--json-output", default=None)
    args = ap.parse_args()

    out = evaluate_slices(args.prediction, args.agent_log, args.horizon)
    output = Path(args.output)
    ensure_dir(output)
    out.to_csv(output, index=False)
    if output.suffix != ".md":
        md_path = output.with_suffix(".md")
    else:
        md_path = output
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(out.to_markdown(index=False) if hasattr(out, "to_markdown") else out.to_string(index=False))
    if args.json_output:
        ensure_dir(args.json_output)
        Path(args.json_output).write_text(json.dumps(out.to_dict("records"), indent=2, ensure_ascii=False), encoding="utf-8")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
