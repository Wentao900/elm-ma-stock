"""Train a price-only LambdaMART backbone on Alpha158-like features for one universe."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eval.statistical_tests import benjamini_hochberg, infer_daily_delta
from src.eval.trading_metrics import cumulative_return, max_drawdown, sharpe_ratio
from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.42_run_price_lambdamart_backbone")


def _write_table(df: pd.DataFrame, csv_path: Path, md_path: Path | None = None) -> None:
    ensure_dir(csv_path)
    df.to_csv(csv_path, index=False)
    if md_path is not None:
        ensure_dir(md_path)
        md_path.write_text(df.to_markdown(index=False), encoding="utf-8")


def _daily_rank_score(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    if vals.nunique(dropna=False) <= 1:
        return vals * 0.0
    return vals.rank(method="average", pct=True) * 2.0 - 1.0


def _daily_rankic(df: pd.DataFrame, pred_col: str, *, min_rows: int = 3) -> pd.Series:
    vals = {}
    for dt, g in df.groupby("datetime"):
        g = g.dropna(subset=["target", pred_col])
        if len(g) < min_rows or g[pred_col].nunique() < 2:
            continue
        corr = g["target"].corr(g[pred_col], method="spearman")
        if pd.notna(corr):
            vals[pd.Timestamp(dt)] = float(corr)
    return pd.Series(vals, dtype=float).sort_index()


def _load_panel(universe: str, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    alpha_path = Path(f"data/processed/alpha158_like_{universe}.parquet")
    price_path = Path(f"data/processed/price_features_{universe}.parquet")
    alpha = pd.read_parquet(alpha_path)
    price = pd.read_parquet(price_path, columns=["datetime", "instrument", f"target_ret_{horizon}d"])
    alpha["datetime"] = pd.to_datetime(alpha["datetime"]).dt.normalize()
    price["datetime"] = pd.to_datetime(price["datetime"]).dt.normalize()
    alpha["instrument"] = alpha["instrument"].astype(str)
    price["instrument"] = price["instrument"].astype(str)
    feature_cols = [c for c in alpha.columns if c.startswith("alpha158_rank_")]
    panel = alpha.merge(price.rename(columns={f"target_ret_{horizon}d": "target"}), on=["datetime", "instrument"], how="inner")
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])
    panel["target_rank_label"] = panel.groupby("datetime")["target"].rank(method="average", pct=True)
    panel["target_rank_label"] = np.floor(panel["target_rank_label"].to_numpy(dtype=float) * 20.0).clip(0, 20).astype(int)
    return panel, feature_cols


def _fit_ranker(train: pd.DataFrame, feature_cols: list[str], cfg: dict[str, Any]) -> Pipeline:
    train = train.sort_values(["datetime", "instrument"]).copy()
    counts = train.groupby("datetime").size()
    keep_dates = counts[counts >= 3].index
    train = train[train["datetime"].isin(keep_dates)].copy()
    groups = train.groupby("datetime").size().to_numpy(dtype=int)
    model_cfg = cfg.get("price_lambdamart", {})
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LGBMRanker(
            objective="lambdarank",
            n_estimators=int(model_cfg.get("n_estimators", 200)),
            learning_rate=float(model_cfg.get("learning_rate", 0.03)),
            num_leaves=int(model_cfg.get("num_leaves", 31)),
            min_child_samples=int(model_cfg.get("min_child_samples", 50)),
            subsample=float(model_cfg.get("subsample", 0.9)),
            colsample_bytree=float(model_cfg.get("colsample_bytree", 0.9)),
            random_state=int(cfg.get("seed", 0)),
            verbose=-1,
        )),
    ])
    x = pipe[:-1].fit_transform(train[feature_cols])
    pipe[-1].fit(x, train["target_rank_label"].to_numpy(dtype=int), group=groups)
    return pipe


def _predict(pipe: Pipeline, df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    x = pipe[:-1].transform(df[feature_cols])
    return pd.Series(pipe[-1].predict(x), index=df.index)


def _evaluate(pred: pd.DataFrame, cfg: dict[str, Any], horizon: int, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rank_cfg = cfg.get("rankic", {})
    lag = max(horizon - 1, 0) if rank_cfg.get("newey_west_lag") is None else int(rank_cfg["newey_west_lag"])
    block = horizon + 5 if rank_cfg.get("block_size") is None else int(rank_cfg["block_size"])
    rows = []
    daily_rows = []
    for model, g in pred.groupby("model"):
        ic = _daily_rankic(g, "score")
        base_ic = _daily_rankic(g, "base_score") if "base_score" in g.columns else pd.Series(dtype=float)
        if base_ic.empty:
            daily = pd.DataFrame({"model_rankic": ic}).dropna()
            delta = daily["model_rankic"]
        else:
            daily = pd.DataFrame({"base_rankic": base_ic, "model_rankic": ic}).dropna()
            daily["delta_rankic"] = daily["model_rankic"] - daily["base_rankic"]
            delta = daily["delta_rankic"]
        if not daily.empty:
            tmp = daily.reset_index().rename(columns={"index": "datetime"})
            tmp["model"] = model
            daily_rows.append(tmp)
        inf = infer_daily_delta(delta if not daily.empty else [], nw_lag=lag, block_size=block, num_bootstrap=int(rank_cfg.get("bootstrap_samples", 500)), num_permutations=int(rank_cfg.get("permutations", 500)), seed=int(cfg.get("seed", 42)))
        rows.append({
            "split": split,
            "model": model,
            "n_rows": int(len(g)),
            "n_days": int(inf.n),
            "model_rankic_mean": float(daily["model_rankic"].mean()) if not daily.empty else float("nan"),
            "base_rankic_mean": float(daily["base_rankic"].mean()) if "base_rankic" in daily.columns and not daily.empty else float("nan"),
            "delta_rankic_mean": inf.mean,
            "nw_t": inf.nw_t,
            "nw_p": inf.nw_p,
            "bootstrap_ci_low": inf.bootstrap_ci_low,
            "bootstrap_ci_high": inf.bootstrap_ci_high,
            "sign_p": inf.sign_p,
            "perm_p": inf.perm_p,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = benjamini_hochberg(out["nw_p"])
    return out, pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()


def _portfolio(pred: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    p_cfg = cfg.get("portfolio", {})
    n_groups = int(p_cfg.get("n_groups", 5))
    min_rows = int(p_cfg.get("min_rows_per_day", 20))
    rows = []
    for model, g_model in pred.groupby("model"):
        for cost in p_cfg.get("costs_bps", [0, 10, 50]):
            daily = []
            for dt, g in g_model.groupby("datetime"):
                g = g.dropna(subset=["target", "score"]).copy()
                if len(g) < min_rows or g["score"].nunique() < 2:
                    continue
                groups = max(2, min(n_groups, len(g) // 2))
                g["bucket"] = pd.qcut(g["score"].rank(method="first"), groups, labels=False, duplicates="drop")
                if g["bucket"].nunique() < 2:
                    continue
                gross = float(g[g["bucket"].eq(g["bucket"].max())]["target"].mean() - g[g["bucket"].eq(g["bucket"].min())]["target"].mean())
                daily.append({"datetime": dt, "gross": gross, "net": gross - 2.0 * float(cost) / 1e4})
            d = pd.DataFrame(daily)
            net = d["net"] if not d.empty else pd.Series(dtype=float)
            gross = d["gross"] if not d.empty else pd.Series(dtype=float)
            rows.append({"model": model, "cost_bps": float(cost), "n_days": int(len(d)), "gross_return": cumulative_return(gross), "net_return": cumulative_return(net), "sharpe": sharpe_ratio(net), "max_drawdown": max_drawdown(net), "hit_rate": float((net > 0).mean()) if len(net) else float("nan")})
    return pd.DataFrame(rows)


def run(cfg: dict[str, Any], universe: str, horizon: int) -> None:
    results_dir = Path(cfg.get("paths", {}).get("results_dir", f"results/{universe}").format(universe=universe))
    ensure_dir(results_dir)
    panel, feature_cols = _load_panel(universe, horizon)
    folds = cfg.get("walk_forward", {}).get("folds", [])
    pred_rows = []
    fit_rows = []
    for fold in folds:
        train = panel[pd.to_datetime(panel["datetime"]) <= pd.Timestamp(fold["train_end"])].copy()
        val = panel[(pd.to_datetime(panel["datetime"]) >= pd.Timestamp(fold["validation_start"])) & (pd.to_datetime(panel["datetime"]) <= pd.Timestamp(fold["validation_end"]))].copy()
        test = panel[(pd.to_datetime(panel["datetime"]) >= pd.Timestamp(fold["test_start"])) & (pd.to_datetime(panel["datetime"]) <= pd.Timestamp(fold["test_end"]))].copy()
        if train.empty or test.empty:
            continue
        log.info("%s %s train=%d val=%d test=%d", universe, fold["name"], len(train), len(val), len(test))
        model = _fit_ranker(train, feature_cols, cfg)
        direction = 1.0
        if not val.empty:
            val_score = pd.DataFrame({"datetime": val["datetime"], "target": val["target"], "raw_score": _predict(model, val, feature_cols)})
            val_score["score"] = val_score.groupby("datetime")["raw_score"].transform(_daily_rank_score)
            pos_ic = _daily_rankic(val_score, "score").mean()
            val_score["neg_score"] = -val_score["score"]
            neg_ic = _daily_rankic(val_score, "neg_score").mean()
            if pd.notna(neg_ic) and (pd.isna(pos_ic) or neg_ic > pos_ic):
                direction = -1.0
        out = test[["datetime", "instrument", "target"]].copy()
        out["raw_score"] = direction * _predict(model, test, feature_cols)
        out["score"] = out.groupby("datetime")["raw_score"].transform(_daily_rank_score)
        out["score_direction"] = direction
        out["model"] = "price_lambdamart_alpha158_like"
        out["fold"] = fold["name"]
        pred_rows.append(out)
        fit_rows.append({"fold": fold["name"], "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test), "score_direction": direction})
    pred = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    pred_path = results_dir / f"price_lambdamart_predictions_h{horizon}.parquet"
    ensure_dir(pred_path)
    pred.to_parquet(pred_path, index=False)
    eval_df, daily = _evaluate(pred, cfg, horizon, "purged_walk_forward")
    _write_table(eval_df, results_dir / f"price_lambdamart_eval_h{horizon}.csv", results_dir / f"price_lambdamart_eval_h{horizon}.md")
    ensure_dir(results_dir / f"price_lambdamart_daily_rankic_h{horizon}.parquet")
    daily.to_parquet(results_dir / f"price_lambdamart_daily_rankic_h{horizon}.parquet", index=False)
    frozen = pred[(pd.to_datetime(pred["datetime"]) >= pd.Timestamp(cfg["splits"]["final_test_start"])) & (pd.to_datetime(pred["datetime"]) <= pd.Timestamp(cfg["splits"]["final_test_end"]))].copy()
    frozen_eval, _ = _evaluate(frozen, cfg, horizon, "frozen_2024")
    _write_table(frozen_eval, results_dir / f"price_lambdamart_frozen_2024_h{horizon}.csv", results_dir / f"price_lambdamart_frozen_2024_h{horizon}.md")
    port = _portfolio(pred, cfg)
    _write_table(port, results_dir / f"price_lambdamart_portfolio_h{horizon}.csv", results_dir / f"price_lambdamart_portfolio_h{horizon}.md")
    _write_table(pd.DataFrame(fit_rows), results_dir / f"price_lambdamart_fit_summary_h{horizon}.csv", results_dir / f"price_lambdamart_fit_summary_h{horizon}.md")
    report = [
        f"# {universe.upper()} Price LambdaMART Backbone",
        "",
        "## Purged walk-forward RankIC",
        eval_df.to_markdown(index=False) if not eval_df.empty else "_No rows._",
        "",
        "## Frozen 2024 RankIC",
        frozen_eval.to_markdown(index=False) if not frozen_eval.empty else "_No rows._",
        "",
        "## Portfolio",
        port.to_markdown(index=False) if not port.empty else "_No rows._",
    ]
    (results_dir / f"price_lambdamart_report_h{horizon}.md").write_text("\n".join(report), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_revision_cross_universe.yaml")
    ap.add_argument("--universe", default="csi500", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run(cfg, args.universe, int(args.horizon))
    return 0


if __name__ == "__main__":
    from src.utils import load_yaml
    raise SystemExit(main())
