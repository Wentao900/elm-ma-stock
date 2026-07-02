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


def _load_metric_files(metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_dir.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                payload.setdefault("source", p.stem)
                rows.append(payload)
        except json.JSONDecodeError:
            log.warning("bad json: %s", p)
    return pd.DataFrame(rows)


def _select(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].copy()


def _write_table(t: pd.DataFrame, out_dir: Path, name: str, latex: bool) -> None:
    if t is None or t.empty:
        log.info("skip %s — empty", name)
        return
    t.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(t.to_markdown(index=False) if hasattr(t, "to_markdown") else t.to_string(index=False))
    if latex:
        try:
            with open(out_dir / f"{name}.tex", "w", encoding="utf-8") as f:
                f.write(t.to_latex(index=False, escape=True, float_format="%.4f"))
        except Exception as exc:
            log.warning("latex export failed for %s: %s", name, exc)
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


def _table_latency(metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(metrics_dir.glob("latency_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        summary = d.get("summary", {}) if isinstance(d.get("summary"), dict) else {}
        row = {"run": p.stem.replace("latency_", "")}
        for stage in ("multi_agent_decision", "llm_call", "llm_cache_hit",
                      "coordinator_aggregate", "agent_numerical_agent",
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


def _table_ablation_benchmark(metrics_dir: Path) -> Optional[pd.DataFrame]:
    p = metrics_dir / "mini_benchmark_ablation.csv"
    if p.exists():
        df = pd.read_csv(p)
        return _select(df, ["run", "ic_cs", "rank_ic", "direction_acc", "mcc", "sharpe", "cr", "mdd"])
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


def _table_csv(metrics_dir: Path, name: str) -> Optional[pd.DataFrame]:
    p = metrics_dir / name
    if not p.exists():
        return None
    return pd.read_csv(p)


def _table_residual_significance(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "residual_memory_significance_diagnostics_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "activated_n", "activation_rate",
        "active_mean_abs_delta", "active_mean_abs_tstat", "active_mean_effective_n",
        "delta_ic_cs", "delta_rank_ic", "delta_ls_alpha_sharpe",
    ])


def _table_yearly_residual_robustness(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "yearly_residual_memory_robustness_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "year", "horizon", "bucket", "n", "n_days",
        "delta_ic_cs", "delta_rank_ic", "delta_ls_alpha_sharpe",
    ])


def _table_horizon_residual_robustness(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "horizon_residual_memory_robustness.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days",
        "delta_ic_cs", "delta_rank_ic", "delta_ls_alpha_sharpe",
    ])


def _table_paired_alpha_significance(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "paired_alpha_significance_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_ls_delta",
        "t_stat", "p_value", "ci95_low", "ci95_high", "win_rate",
    ])


def _table_event_memory_dataset_audit(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "event_memory_dataset_audit_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "year", "panel_samples", "panel_symbols", "panel_days",
        "event_available_rate", "high_confidence_rate", "directional_rate",
        "ex_ante_shock_rate", "ex_post_abnormal_rate", "low_quality_event_rate",
        "raw_event_count", "unique_event_clusters", "duplicate_event_rate",
        "after_close_proxy_rate", "avg_event_quality",
        "memory_cases_before_year", "memory_unique_instruments_before_year",
    ])


def _table_time_series_forecast_tests(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_forecast_tests_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "loss_metric", "n", "n_days",
        "mean_loss_improvement", "newey_west_lag", "newey_west_t", "p_value",
    ])


def _table_time_series_alpha_newey_west(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_alpha_newey_west_h5.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_ls_alpha_improvement",
        "newey_west_lag", "newey_west_t", "p_value", "win_rate",
    ])


def _table_rank_overlay_rank_ic_newey_west(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_rank_ic_newey_west_h5_rank_overlay_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_rank_ic_improvement",
        "newey_west_lag", "newey_west_t", "p_value", "win_rate",
    ])


def _table_rank_overlay_alpha_newey_west(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_alpha_newey_west_h5_rank_overlay_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_ls_alpha_improvement",
        "newey_west_lag", "newey_west_t", "p_value", "win_rate",
    ])


def _table_reliable_rank_ic_newey_west(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_rank_ic_newey_west_h5_rank_reliable_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_rank_ic_improvement",
        "newey_west_lag", "newey_west_t", "p_value", "win_rate",
    ])


def _table_reliable_alpha_newey_west(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "time_series_alpha_newey_west_h5_rank_reliable_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_ls_alpha_improvement",
        "newey_west_lag", "newey_west_t", "p_value", "win_rate",
    ])


def _table_reliable_yearly_robustness(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "yearly_residual_memory_robustness_h5_rank_reliable_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "year", "horizon", "bucket", "n", "n_days",
        "delta_ic_cs", "delta_rank_ic", "delta_ls_alpha_sharpe",
    ])


def _table_reliable_paired_alpha(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "paired_alpha_significance_h5_rank_reliable_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "horizon", "bucket", "n", "n_days", "mean_daily_ls_delta",
        "t_stat", "p_value", "ci95_low", "ci95_high", "win_rate",
    ])


def _table_horizon_reliable_lightgbm(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "horizon_reliable_lightgbm_summary.csv")
    if df is None:
        return None
    return _select(df, [
        "experiment", "horizon", "bucket", "n", "n_days",
        "rank_ic_improvement", "rank_ic_nw_t", "rank_ic_p_value",
        "ls_alpha_improvement", "ls_alpha_nw_t", "ls_alpha_p_value",
    ])


def _table_activation_error_by_year(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "activation_error_by_year_h5_rank_overlay_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "year", "activated_n", "residual_direction_hit_rate", "rank_move_help_rate",
        "target_direction_hit_rate", "mean_tstat", "mean_similarity", "mean_confidence",
    ])


def _table_activation_error_by_event_type(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "activation_error_by_event_type_h5_rank_overlay_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "event_type", "activated_n", "residual_direction_hit_rate", "rank_move_help_rate",
        "target_direction_hit_rate", "mean_tstat", "mean_similarity", "mean_confidence",
    ])


def _table_activation_error_by_horizon(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "activation_error_by_horizon_h5_rank_overlay_2021_2024.csv")
    if df is None:
        return None
    return _select(df, [
        "impact_horizon", "activated_n", "residual_direction_hit_rate", "rank_move_help_rate",
        "target_direction_hit_rate", "mean_tstat", "mean_similarity", "mean_confidence",
    ])


def _table_method_boundary_summary(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "method_boundary_summary.csv")
    if df is None:
        return None
    return _select(df, [
        "experiment", "backbone", "horizon", "overlay", "bucket", "n", "n_days",
        "rank_ic_improvement", "rank_ic_nw_t", "rank_ic_p_value",
        "ls_alpha_improvement", "ls_alpha_nw_t", "ls_alpha_p_value",
        "evidence_status", "interpretation",
    ])


def _table_method_boundary_availability(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _table_csv(metrics_dir, "method_boundary_availability.csv")
    if df is None:
        return None
    return _select(df, [
        "backbone", "horizon", "prediction_available", "metric_available", "status", "note",
    ])


def _latest_reviewer_csv(metrics_dir: Path, prefix: str) -> Optional[pd.DataFrame]:
    paths = sorted(metrics_dir.glob(f"{prefix}*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        return None
    return pd.read_csv(paths[0])


def _table_reviewer_main(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _latest_reviewer_csv(metrics_dir, "residual_memory_statistics_h5")
    if df is None:
        return None
    return _select(df[(df.get("bucket") == "all") & (df.get("metric") == "delta_rankic")], [
        "experiment_id", "horizon", "bucket", "metric", "mean", "nw_t", "nw_p", "fdr_p",
        "bootstrap_ci_low", "bootstrap_ci_high", "n_days", "num_samples",
    ])


def _table_reviewer_heldout(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _latest_reviewer_csv(metrics_dir, "residual_memory_2024_heldout_statistics_h5")
    if df is None:
        return None
    return _select(df, [
        "experiment_id", "horizon", "bucket", "metric", "mean", "nw_t", "nw_p", "fdr_p",
        "bootstrap_ci_low", "bootstrap_ci_high", "n_days", "num_samples",
    ])


def _table_reviewer_cost(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _latest_reviewer_csv(metrics_dir, "residual_memory_cost_sweep_h5")
    if df is None:
        return None
    return _select(df, [
        "model", "portfolio", "cost_bps", "gross_return", "net_return", "annual_return",
        "annual_vol", "sharpe", "max_drawdown", "turnover", "hit_rate", "num_days",
    ])


def _table_reviewer_leakage(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _latest_reviewer_csv(metrics_dir, "residual_memory_leakage_audit_h5")
    if df is None:
        return None
    return _select(df, ["check_name", "status", "n_checked", "n_failed", "max_violation_days", "note"])


def _table_reviewer_gate(metrics_dir: Path) -> Optional[pd.DataFrame]:
    df = _latest_reviewer_csv(metrics_dir, "residual_memory_gate_consistency_h5")
    if df is None:
        return None
    return _select(df, ["check_name", "status", "n_checked", "n_failed"])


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

    df = _load_metric_files(metrics_dir)
    if not df.empty:
        _write_table(_table_prediction(df), out_dir, "table1_prediction", args.latex)
        _write_table(_table_trading(df),    out_dir, "table2_trading",    args.latex)
        ab = _table_ablation_benchmark(metrics_dir)
        if ab is not None and not ab.empty:
            _write_table(ab, out_dir, "table3_ablation", args.latex)
        else:
            _write_table(_table_ablation(df), out_dir, "table3_ablation", args.latex)
        _write_table(_table_conflict(df),   out_dir, "table4_conflict",   args.latex)
    else:
        log.warning("no metric files found in %s", metrics_dir)

    # V3 tables (read specialised files directly)
    _write_table(_table_llm_quality(metrics_dir), out_dir, "table5_llm_quality",   args.latex)
    _write_table(_table_latency(metrics_dir),     out_dir, "table6_latency",       args.latex)
    _write_table(_table_multi_horizon(metrics_dir), out_dir, "table7_multi_horizon", args.latex)
    _write_table(_table_sector(metrics_dir),      out_dir, "table8_sector",         args.latex)
    _write_table(_table_mini_benchmark(metrics_dir), out_dir, "table9_mini_benchmark", args.latex)
    _write_table(_table_decile(metrics_dir), out_dir, "table11_decile_alpha", args.latex)
    _write_table(_table_rolling_benchmark(metrics_dir), out_dir, "table10_rolling_benchmark", args.latex)
    _write_table(_table_csv(metrics_dir, "event_quality_buckets_h5.csv"), out_dir, "table49_event_quality_buckets", args.latex)
    _write_table(_table_csv(metrics_dir, "memory_contribution_h5.csv"), out_dir, "table50_memory_contribution", args.latex)
    _write_table(_table_csv(metrics_dir, "low_quality_event_stress_h5.csv"), out_dir, "table51_low_quality_event_stress", args.latex)
    _write_table(_table_csv(metrics_dir, "qlib_memory_overlay_buckets_h5.csv"), out_dir, "table52_qlib_memory_overlay", args.latex)
    _write_table(_table_csv(metrics_dir, "residual_memory_overlay_buckets_h5.csv"), out_dir, "table53_residual_memory_overlay", args.latex)
    _write_table(_table_residual_significance(metrics_dir), out_dir, "table54_residual_memory_significance", args.latex)
    _write_table(_table_yearly_residual_robustness(metrics_dir), out_dir, "table55_yearly_residual_memory_robustness", args.latex)
    _write_table(_table_horizon_residual_robustness(metrics_dir), out_dir, "table56_horizon_residual_memory_robustness", args.latex)
    _write_table(_table_paired_alpha_significance(metrics_dir), out_dir, "table57_paired_alpha_significance", args.latex)
    _write_table(_table_event_memory_dataset_audit(metrics_dir), out_dir, "table58_event_memory_dataset_audit", args.latex)
    _write_table(_table_time_series_forecast_tests(metrics_dir), out_dir, "table59_time_series_forecast_tests", args.latex)
    _write_table(_table_time_series_alpha_newey_west(metrics_dir), out_dir, "table60_time_series_alpha_newey_west", args.latex)
    _write_table(_table_rank_overlay_rank_ic_newey_west(metrics_dir), out_dir, "table61_rank_overlay_rank_ic_newey_west", args.latex)
    _write_table(_table_rank_overlay_alpha_newey_west(metrics_dir), out_dir, "table62_rank_overlay_alpha_newey_west", args.latex)
    _write_table(_table_activation_error_by_year(metrics_dir), out_dir, "table63_activation_error_by_year", args.latex)
    _write_table(_table_activation_error_by_event_type(metrics_dir), out_dir, "table64_activation_error_by_event_type", args.latex)
    _write_table(_table_activation_error_by_horizon(metrics_dir), out_dir, "table65_activation_error_by_horizon", args.latex)
    _write_table(_table_reliable_rank_ic_newey_west(metrics_dir), out_dir, "table66_reliable_rank_ic_newey_west", args.latex)
    _write_table(_table_reliable_alpha_newey_west(metrics_dir), out_dir, "table67_reliable_alpha_newey_west", args.latex)
    _write_table(_table_reliable_yearly_robustness(metrics_dir), out_dir, "table68_reliable_yearly_robustness", args.latex)
    _write_table(_table_reliable_paired_alpha(metrics_dir), out_dir, "table69_reliable_paired_alpha", args.latex)
    _write_table(_table_horizon_reliable_lightgbm(metrics_dir), out_dir, "table70_horizon_reliable_lightgbm", args.latex)
    _write_table(_table_method_boundary_summary(metrics_dir), out_dir, "table71_method_boundary_summary", args.latex)
    _write_table(_table_method_boundary_availability(metrics_dir), out_dir, "table72_method_boundary_availability", args.latex)
    _write_table(_table_reviewer_main(metrics_dir), out_dir, "table73_reviewer_main_rankic", args.latex)
    _write_table(_table_reviewer_heldout(metrics_dir), out_dir, "table74_reviewer_heldout_2024", args.latex)
    _write_table(_table_reviewer_cost(metrics_dir), out_dir, "table75_reviewer_trading_cost", args.latex)
    _write_table(_table_reviewer_leakage(metrics_dir), out_dir, "table76_reviewer_leakage_audit", args.latex)
    _write_table(_table_reviewer_gate(metrics_dir), out_dir, "table77_reviewer_gate_consistency", args.latex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
