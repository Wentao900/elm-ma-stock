"""
scripts/08_make_tables.py  (V3 upgrade, spec §8.2 + §16.3)

Produce the paper tables:
    Table 1: Prediction performance
    Table 2: Trading backtest
    Table 3: Multi-Agent ablation
    Table 4: High-conflict sample analysis
    Table 5: LLM structuring quality          (V3)
    Table 6: Latency / cost SLA               (V3)
    Table 7: Multi-horizon prediction         (V3)
    Table 8: Per-sector backtest              (V3)

All tables are written as CSV, Markdown, and LaTeX (`--latex`) under
`outputs/tables/`.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.08_make_tables")


PREDICTION_COLS = {
    "mae", "rmse", "ic", "ic_cs", "icir", "rank_ic", "rank_icir",
    "direction_acc", "macro_f1", "mcc",
}
TRADING_COLS = {"cr", "arr", "sharpe", "sortino", "mdd", "volatility", "turnover", "avg_cost"}
CONFLICT_COLS = {"high_conflict_dir_acc", "high_conflict_cr", "high_conflict_mdd", "high_conflict_count"}
AUXILIARY_PREFIXES = ("latency_", "multi_horizon_", "portfolio_", "rolling_")
AUXILIARY_STEMS = {
    "csi300_sector_coverage",
    "event_calibration",
    "lag_classifier_train",
    "llm_structuring_quality",
    "rolling_benchmark",
    "rolling_benchmark_csi300",
}


def _is_auxiliary_stem(stem: str) -> bool:
    return stem in AUXILIARY_STEMS or any(stem.startswith(prefix) for prefix in AUXILIARY_PREFIXES)


def _load_json_metric_rows(metrics_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(metrics_dir.glob("*.json")):
        if _is_auxiliary_stem(p.stem):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                payload.setdefault("source", p.stem)
                payload.setdefault("run", p.stem)
                rows.append(payload)
        except json.JSONDecodeError:
            log.warning("bad json: %s", p)
    return rows


def _is_auxiliary_metric(row: dict) -> bool:
    stem = row.get("source", row.get("run", ""))
    return _is_auxiliary_stem(stem)


def _load_metric_files(metrics_dir: Path) -> pd.DataFrame:
    rows = [row for row in _load_json_metric_rows(metrics_dir) if not _is_auxiliary_metric(row)]
    return pd.DataFrame(rows)


def _load_prediction_metrics(metrics_dir: Path) -> pd.DataFrame:
    rows = [
        row for row in _load_json_metric_rows(metrics_dir)
        if not _is_auxiliary_metric(row) and PREDICTION_COLS.intersection(row)
    ]
    return pd.DataFrame(rows)


def _load_trading_metrics(metrics_dir: Path) -> pd.DataFrame:
    rows = [
        row for row in _load_json_metric_rows(metrics_dir)
        if not _is_auxiliary_metric(row) and TRADING_COLS.intersection(row)
    ]
    return pd.DataFrame(rows)


def _load_conflict_metrics(metrics_dir: Path) -> pd.DataFrame:
    rows = [
        row for row in _load_json_metric_rows(metrics_dir)
        if not _is_auxiliary_metric(row) and CONFLICT_COLS.intersection(row)
    ]
    return pd.DataFrame(rows)


def _select(df: Optional[pd.DataFrame], cols) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return df[[c for c in cols if c in df.columns]].copy()


def _latex_escape(value) -> str:
    text = "" if pd.isna(value) else str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(old, new)
    return text


def _format_cell(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _to_latex_tabular(t: pd.DataFrame) -> str:
    cols = list(t.columns)
    spec = "l" * len(cols)
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    lines.append(" & ".join(_latex_escape(c) for c in cols) + r" \\")
    lines.append("\\midrule")
    for _, row in t.iterrows():
        lines.append(" & ".join(_latex_escape(_format_cell(row[c])) for c in cols) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def _write_table(t: pd.DataFrame, out_dir: Path, name: str, latex: bool) -> None:
    if t is None or t.empty:
        log.info("skip %s — empty", name)
        for suffix in (".csv", ".md", ".tex"):
            stale = out_dir / f"{name}{suffix}"
            if stale.exists():
                stale.unlink()
        return
    t.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(t.to_markdown(index=False) if hasattr(t, "to_markdown") else t.to_string(index=False))
    if latex:
        with open(out_dir / f"{name}.tex", "w", encoding="utf-8") as f:
            f.write(_to_latex_tabular(t))
    log.info("wrote %s (%d rows)", name, len(t))


# ---------- V1 tables ----------------------------------------------------------------
def _table_prediction(df): return _select(df,
    ["run", "mae", "rmse", "ic", "ic_cs", "icir", "rank_ic", "rank_icir",
     "direction_acc", "macro_f1", "mcc"])


def _table_trading(df): return _select(df,
    ["run", "cr", "arr", "sharpe", "sortino", "mdd", "volatility", "turnover", "avg_cost"])


def _table_ablation(df): return _select(df,
    ["run", "direction_acc", "cr", "sharpe", "mdd"])


def _table_conflict(df): return _select(df,
    ["run", "high_conflict_dir_acc", "high_conflict_cr",
     "high_conflict_mdd", "high_conflict_count"])


# ---------- V3 tables ----------------------------------------------------------------
def _table_llm_quality(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "llm_structuring_quality.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    return pd.DataFrame([d])


def _load_latency_summary(p: Path) -> dict:
    decoder = json.JSONDecoder()
    size = p.stat().st_size
    for chunk_size in (1_000_000, 4_000_000, 16_000_000):
        with open(p, "rb") as f:
            f.seek(max(0, size - chunk_size))
            tail = f.read().decode("utf-8", errors="ignore")
        marker = '"summary"'
        idx = tail.find(marker)
        if idx < 0:
            continue
        colon = tail.find(":", idx + len(marker))
        brace = tail.find("{", colon)
        if colon < 0 or brace < 0:
            continue
        try:
            summary, _ = decoder.raw_decode(tail[brace:])
        except json.JSONDecodeError:
            continue
        return summary if isinstance(summary, dict) else {}
    log.warning("could not read latency summary without loading records: %s", p)
    return {}


def _table_latency(metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_dir.glob("latency_*.json")):
        summary = _load_latency_summary(p)
        row = {"run": p.stem.replace("latency_", "")}
        for stage in ("multi_agent_decision", "llm_call", "llm_cache_hit",
                      "coordinator_aggregate", "agent_numerical", "agent_event",
                      "agent_memory_lag", "agent_risk", "agent_numerical_agent",
                      "agent_event_agent", "agent_memory_lag_agent",
                      "agent_risk_agent"):
            agg = summary.get(stage, {})
            if agg:
                row[f"{stage}__n"] = agg.get("count")
                row[f"{stage}__mean_ms"] = agg.get("mean_ms")
                row[f"{stage}__p95_ms"] = agg.get("p95_ms")
        rows.append(row)
    return pd.DataFrame(rows)


def _table_multi_horizon(metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_dir.glob("multi_horizon_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        backbone = d.get("backbone", p.stem)
        for k, v in d.items():
            if not (isinstance(k, str) and k.startswith("h") and k[1:].isdigit() and isinstance(v, dict)):
                continue
            rows.append({
                "backbone": backbone,
                "horizon": int(k[1:]),
                "mae": v.get("mae"),
                "rmse": v.get("rmse"),
                "ic": v.get("ic"),
                "rank_ic": v.get("rank_ic"),
                "direction_acc": v.get("direction_acc"),
            })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["backbone", "horizon"]).reset_index(drop=True)


def _table_sector(metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_dir.glob("portfolio_*__sectors.csv")):
        df = pd.read_csv(p)
        df.insert(0, "run", p.stem.replace("portfolio_", "").replace("__sectors", ""))
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _table_mini_benchmark(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "mini_benchmark_summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cols = [
        "run", "model", "n_test", "ic_cs", "icir", "rank_ic", "rank_icir",
        "direction_acc", "mcc", "sharpe", "cr", "mdd",
        "regime_bull_sharpe", "regime_sideways_sharpe", "regime_bear_sharpe",
    ]
    return _select(df, cols)


def _order_ablation_rows(df: pd.DataFrame) -> pd.DataFrame:
    order = [
        "numeric_only", "numeric_event", "numeric_memory", "no_memory",
        "core_elm_ma", "risk_overlay", "no_conflict", "simple_vote",
        "no_event", "event_memory",
    ]
    if df.empty or "run" not in df.columns:
        return df
    rank = {name: i for i, name in enumerate(order)}
    out = df.copy()
    out["_order"] = out["run"].astype(str).map(lambda r: rank.get(r.replace("ablation__", "").replace("__elm_ma_h5", ""), 999))
    return out.sort_values(["_order", "run"]).drop(columns=["_order"])


def _table_ablation_benchmark(metrics_dir: Path, metric_df: Optional[pd.DataFrame] = None) -> Optional[pd.DataFrame]:
    p = metrics_dir / "mini_benchmark_ablation.csv"
    cols = ["run", "ic_cs", "rank_ic", "direction_acc", "mcc", "sharpe", "cr", "mdd"]
    if p.exists():
        df = _order_ablation_rows(pd.read_csv(p))
        return _select(df, cols)
    if metric_df is not None and not metric_df.empty and "run" in metric_df.columns:
        ab = metric_df[metric_df["run"].astype(str).str.contains("ablation__", na=False)].copy()
        if not ab.empty:
            return _select(_order_ablation_rows(ab), cols)
    return None


def _table_decile(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "mini_benchmark_decile.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return _select(df, [
        "run", "model", "decile_spread_mean", "decile_spread_ir",
        "decile_monotonicity", "ls_alpha_sharpe", "ls_alpha_cr",
        "ls_alpha_mdd", "excess_alpha_sharpe", "n_decile_days",
    ])


def _table_rolling_benchmark(metrics_dir: Path) -> Optional[pd.DataFrame]:
    for name in ("rolling_benchmark_csi300.json", "rolling_benchmark.json"):
        p = metrics_dir / name
        if p.exists():
            break
    else:
        p = None
    if p is None or not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    row = {k: d[k] for k in (
        "universe", "n_windows", "n_symbols", "horizon", "model",
        "date_range_start", "date_range_end",
        "pooled_sharpe_signal", "pooled_sharpe_decile_ls",
        "pooled_cr_signal", "pooled_mdd_signal",
        "buy_hold_sharpe", "buy_hold_cr",
        "mean_window_ic_cs", "mean_window_sharpe_signal",
        "mean_window_sharpe_decile_ls", "mean_window_decile_spread",
        "pooled_sharpe", "pooled_cr", "pooled_mdd", "mean_window_sharpe",
    ) if k in d}
    return pd.DataFrame([row])


def _table_abnormal_benchmark(metrics_dir: Path) -> Optional[pd.DataFrame]:
    rows = []
    cols = [
        "target_view", "run", "model", "ic", "rank_ic", "direction_acc", "mcc",
        "sharpe", "ls_alpha_sharpe", "decile_spread_mean", "n_test",
    ]
    for target_view, name in (
        ("native_abnormal", "mini_benchmark_abnormal_native_summary.csv"),
        ("raw_return", "mini_benchmark_abnormal_raw_summary.csv"),
    ):
        p = metrics_dir / name
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df.insert(0, "target_view", target_view)
        rows.append(_select(df, cols))
    return pd.concat(rows, ignore_index=True) if rows else None


def _table_causal_validity_slices(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir.parent / "tables" / "table_causal_validity_slices_paper.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def _table_coordinator_calibrator_oos(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "coordinator_calibrator_h5_causaldiag_oos.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    rows = []
    for variant in ("base", "calibrated"):
        m = d.get(variant, {})
        rows.append({
            "variant": variant,
            "split_date": d.get("split_date"),
            "n_train": d.get("n_train"),
            "n_test": d.get("n_test"),
            "ic": m.get("ic"),
            "rank_ic": m.get("rank_ic"),
            "icir": m.get("icir"),
            "rank_icir": m.get("rank_icir"),
            "direction_acc": m.get("direction_acc"),
            "macro_f1": m.get("macro_f1"),
            "mcc": m.get("mcc"),
        })
    return pd.DataFrame(rows)


def _table_causal_gated_hybrid(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "causal_gated_elm_ma_h5.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    cols = [
        "run", "n_test", "ic", "rank_ic", "direction_acc", "mcc", "sharpe",
        "ls_alpha_sharpe", "gate_coverage", "causal_validity_threshold",
        "threshold_source", "validation_start", "validation_end",
    ]
    return pd.DataFrame([{c: d.get(c) for c in cols}])


def _table_abnormal_reconstruction_diagnostic(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "abnormal_reconstructed_h5_summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    cols = [
        "run", "model", "seed", "prediction_mode", "ic", "rank_ic", "direction_acc",
        "mcc", "sharpe", "ls_alpha_sharpe", "decile_spread_mean",
    ]
    return _select(df, cols)


def _table_causal_gate_sensitivity(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "causal_gate_sensitivity_h5.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return _select(df, [
        "threshold_quantile", "threshold", "gate_coverage", "ic", "rank_ic",
        "direction_acc", "mcc", "sharpe", "ls_alpha_sharpe",
    ])


def _table_elm_ma_abnormal_target(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "elm_ma_abnormal_target_h5_summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return _select(df, [
        "run", "target_view", "ic", "rank_ic", "direction_acc", "mcc",
        "sharpe", "ls_alpha_sharpe", "decile_spread_mean",
    ])


def _table_monthly_stability(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "monthly_stability_h5_summary.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return _select(df, [
        "run", "n_months", "ic_mean", "ic_std", "ic_positive_rate",
        "rank_ic_mean", "rank_ic_std", "rank_ic_positive_rate",
        "direction_acc_mean", "mcc_mean", "decile_spread_mean_mean",
        "ls_alpha_sharpe_mean", "ls_alpha_sharpe_positive_rate",
    ])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", default="outputs/metrics")
    ap.add_argument("--output_dir",  default="outputs/tables")
    ap.add_argument("--latex", action="store_true",
                    help="emit .tex files alongside .csv/.md (V3, spec §16.3)")
    args = ap.parse_args()

    metrics_dir = Path(args.metrics_dir)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir / ".keep")

    pred_df = _load_prediction_metrics(metrics_dir)
    trade_df = _load_trading_metrics(metrics_dir)
    conflict_df = _load_conflict_metrics(metrics_dir)
    if pred_df.empty and trade_df.empty and conflict_df.empty:
        log.warning("no model metric files found in %s", metrics_dir)
    else:
        _write_table(_table_prediction(pred_df), out_dir, "table1_prediction", args.latex)
        _write_table(_table_trading(trade_df), out_dir, "table2_trading", args.latex)
        metric_df = _load_metric_files(metrics_dir)
        ab = _table_ablation_benchmark(metrics_dir, metric_df)
        if ab is not None and not ab.empty:
            _write_table(ab, out_dir, "table3_ablation", args.latex)
        else:
            log.warning("skip table3_ablation — no ablation benchmark or ablation__ metrics found")
        _write_table(_table_conflict(conflict_df), out_dir, "table4_conflict", args.latex)

    # V3 tables (read specialised files directly)
    _write_table(_table_llm_quality(metrics_dir), out_dir, "table5_llm_quality",   args.latex)
    _write_table(_table_latency(metrics_dir),     out_dir, "table6_latency",       args.latex)
    _write_table(_table_multi_horizon(metrics_dir), out_dir, "table7_multi_horizon", args.latex)
    _write_table(_table_sector(metrics_dir),      out_dir, "table8_sector",         args.latex)
    _write_table(_table_mini_benchmark(metrics_dir), out_dir, "table9_mini_benchmark", args.latex)
    _write_table(_table_rolling_benchmark(metrics_dir), out_dir, "table10_rolling_benchmark", args.latex)
    _write_table(_table_decile(metrics_dir), out_dir, "table11_decile_alpha", args.latex)
    _write_table(_table_abnormal_benchmark(metrics_dir), out_dir, "table12_abnormal_benchmark", args.latex)
    _write_table(_table_causal_validity_slices(metrics_dir), out_dir, "table13_causal_validity_slices", args.latex)
    _write_table(_table_coordinator_calibrator_oos(metrics_dir), out_dir, "table14_coordinator_calibrator_oos", args.latex)
    _write_table(_table_causal_gated_hybrid(metrics_dir), out_dir, "table15_causal_gated_hybrid", args.latex)
    _write_table(_table_abnormal_reconstruction_diagnostic(metrics_dir), out_dir, "table16_abnormal_reconstruction_diagnostic", args.latex)
    _write_table(_table_causal_gate_sensitivity(metrics_dir), out_dir, "table17_causal_gate_sensitivity", args.latex)
    _write_table(_table_elm_ma_abnormal_target(metrics_dir), out_dir, "table18_elm_ma_abnormal_target", args.latex)
    _write_table(_table_monthly_stability(metrics_dir), out_dir, "table19_monthly_stability", args.latex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
