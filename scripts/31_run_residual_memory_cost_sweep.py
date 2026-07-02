"""Trading-cost sensitivity for residual-memory prediction artifacts."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.decile_metrics import _daily_decile_spreads
from src.eval.trading_metrics import annualised_return, max_drawdown, sharpe_ratio
from src.utils import ensure_dir, get_logger

log = get_logger("scripts.31_run_residual_memory_cost_sweep")

DEFAULT_MODELS = [
    "qlib_backbone",
    "residual_memory_rank_reliable",
    "residual_memory_rank_no_gate",
    "residual_memory_rank_stat_gate_only",
    "residual_memory_rank_semantic_gate_only",
    "residual_memory_event_type_mean",
    "residual_memory_random_embedding",
    "residual_memory_significant",
]


def _load(path: Path, horizon: int) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in df.columns and tgt in df.columns:
        df = df.rename(columns={tgt: "target"})
    return df[["datetime", "instrument", "target", "y_pred"]].replace([np.inf, -np.inf], np.nan).dropna()


def cost_metrics(df: pd.DataFrame, *, model: str, cost_bps: float, n_groups: int = 10, freq: int = 252) -> dict[str, object]:
    spreads = _daily_decile_spreads(df, target_col="target", pred_col="y_pred", n_groups=n_groups)
    if spreads.empty:
        return {"model": model, "portfolio": "long_short_decile", "cost_bps": cost_bps, "num_days": 0}
    gross = spreads.set_index("datetime")["spread"].sort_index()
    turnover = pd.Series(2.0, index=gross.index)
    cost = turnover * float(cost_bps) / 10000.0
    net = gross - cost
    return {
        "model": model,
        "portfolio": "long_short_decile",
        "cost_bps": float(cost_bps),
        "gross_return": float(gross.mean()),
        "net_return": float(net.mean()),
        "annual_return": annualised_return(net, freq=freq),
        "annual_vol": float(net.std(ddof=1) * np.sqrt(freq)) if len(net) > 1 else 0.0,
        "sharpe": sharpe_ratio(net, freq=freq),
        "max_drawdown": max_drawdown(net),
        "turnover": float(turnover.mean()),
        "hit_rate": float((net > 0).mean()),
        "long_leg_return": float(spreads["top_ret"].mean()),
        "short_leg_return": float(-spreads["bottom_ret"].mean()),
        "num_holdings": float(spreads["n"].mean() / max(float(spreads["n_groups"].mean()), 1.0) * 2.0),
        "num_days": int(len(net)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--cost-bps", default="0,5,10,20,50")
    ap.add_argument("--qlib-prediction", default="outputs/predictions/csi300/baselines/qlib_alpha158_h5_s1.parquet")
    args = ap.parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    rows = []
    costs = [float(x.strip()) for x in args.cost_bps.split(",") if x.strip()]
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        if model == "qlib_backbone":
            path = Path(args.qlib_prediction)
        else:
            path = Path(f"outputs/predictions/csi300/{model}_h{args.horizon}{tag}.parquet")
        if not path.exists():
            log.warning("skip missing prediction: %s", path)
            continue
        df = _load(path, args.horizon)
        for cost in costs:
            rows.append(cost_metrics(df, model=model, cost_bps=cost))
    out = pd.DataFrame(rows)
    out_path = Path("outputs/metrics") / f"residual_memory_cost_sweep_h{args.horizon}{tag}.csv"
    ensure_dir(out_path)
    out.to_csv(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
