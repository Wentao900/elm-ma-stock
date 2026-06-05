"""
scripts/19_run_method_c_report.py

Aggregate Method-C evidence:
  - Primary: 17-stock mini-benchmark (2024 test, LLM + multi-agent)
  - Robustness: CSI300 rolling numeric baseline (647 stocks, 2015+)
  - Explicit limitations (no over-claim)

Writes: outputs/reports/method_c_summary.md
        outputs/metrics/method_c_summary.json
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ensure_dir, get_logger, load_yaml

log = get_logger("scripts.19_run_method_c_report")


def _load_json(p: Path) -> dict:
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _row(df: pd.DataFrame, run: str) -> dict:
    sub = df[df["run"] == run]
    return sub.iloc[0].to_dict() if not sub.empty else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_config", default="configs/benchmark.yaml")
    args = ap.parse_args()
    bench = load_yaml(args.benchmark_config)

    mini = pd.read_csv(bench["paths"]["summary_csv"]) if Path(bench["paths"]["summary_csv"]).exists() else pd.DataFrame()
    rolling = _load_json(Path("outputs/metrics/rolling_benchmark_csi300.json"))
    if not rolling:
        rolling = _load_json(Path("outputs/metrics/rolling_benchmark.json"))

    elm = _row(mini, "elm_ma")
    lgb = _row(mini, "lightgbm_s2") if "lightgbm_s2" in mini.get("run", pd.Series()).values else {}
    num = _row(mini, "numeric_only")
    refs = bench.get("published_refs", {})

    primary = {
        "universe": "17 curated A-shares (cninfo announcements + LLM)",
        "test_period": f"{elm.get('test_start', '2024')} – {elm.get('test_end', '')}",
        "ic_cs": elm.get("ic_cs"),
        "rank_ic": elm.get("rank_ic"),
        "direction_acc": elm.get("direction_acc"),
        "mcc": elm.get("mcc"),
        "sharpe": elm.get("sharpe"),
        "mdd": elm.get("mdd"),
        "decile_spread_mean": elm.get("decile_spread_mean"),
        "ls_alpha_sharpe": elm.get("ls_alpha_sharpe"),
        "excess_alpha_sharpe": elm.get("excess_alpha_sharpe"),
        "vs_numeric_only_ls_sharpe_delta": (
            (elm.get("ls_alpha_sharpe") or 0) - (num.get("ls_alpha_sharpe") or 0)
            if elm and num else None
        ),
        "vs_lightgbm_ic_cs_delta": (
            (elm.get("ic_cs") or 0) - (lgb.get("ic_cs") or 0) if elm and lgb else None
        ),
    }

    robustness = {
        "universe": rolling.get("universe", "csi300_full"),
        "n_symbols": rolling.get("n_symbols"),
        "n_windows": rolling.get("n_windows"),
        "date_range": f"{rolling.get('date_range_start')} – {rolling.get('date_range_end')}",
        "mean_window_ic_cs": rolling.get("mean_window_ic_cs"),
        "mean_window_sharpe_signal": rolling.get("mean_window_sharpe_signal"),
        "mean_window_sharpe_decile_ls": rolling.get("mean_window_sharpe_decile_ls"),
        "pooled_sharpe_signal": rolling.get("pooled_sharpe_signal"),
        "pooled_sharpe_decile_ls": rolling.get("pooled_sharpe_decile_ls"),
        "pooled_mdd_signal": rolling.get("pooled_mdd_signal"),
        "buy_hold_sharpe": rolling.get("buy_hold_sharpe"),
        "act_lightgbm_ic_cs_ref": refs.get("lightgbm_csi300", {}).get("ic_cs"),
    }

    limitations = [
        "Primary evaluation uses 17 liquid A-shares with cninfo LLM events, not full CSI300.",
        "LLM structuring was not run on all 647 CSI300 members (cost/time).",
        "CSI300 rolling uses numeric LightGBM only; ELM-MA multi-agent not extrapolated to full universe.",
        f"CSI300 mean IC_cs={robustness.get('mean_window_ic_cs')} is below ACT LightGBM ref "
        f"({robustness.get('act_lightgbm_ic_cs_ref')}); do not claim broad-market SOTA.",
        "Regime bear bucket has very few days on 17-stock test; regime Sharpe is noisy.",
        "Paper claim should be: event-driven multi-agent gain on curated universe + honest CSI300 numeric robustness.",
    ]

    claims_ok = [
        f"IC_cs={primary.get('ic_cs'):.3f} on 2024 test (comparable to ACT CSI300 ref ~0.069).",
        f"Direction ACC={primary.get('direction_acc'):.1%}, MCC={primary.get('mcc'):.3f} (StockMem ref ~57%/0.13).",
        f"L/S alpha Sharpe={primary.get('ls_alpha_sharpe'):.2f} vs numeric_only {num.get('ls_alpha_sharpe'):.2f}.",
        "Ablation: removing memory agent collapses L/S alpha (see table3/table11).",
    ] if primary.get("ic_cs") else []

    claims_avoid = [
        "Do NOT claim CSI300 rolling Sharpe leadership.",
        "Do NOT claim StockMem-level ACC/MCC without matching their 4-stock protocol exactly.",
        "Do NOT cite 17-stock Sharpe (~5) as production-ready without longer OOS.",
    ]

    payload = {
        "method": "C_hybrid",
        "primary_results": primary,
        "robustness_csi300": robustness,
        "claims_supported": claims_ok,
        "claims_avoid": claims_avoid,
        "limitations": limitations,
    }

    out_dir = Path("outputs/reports")
    ensure_dir(out_dir / ".keep")
    json_path = Path("outputs/metrics/method_c_summary.json")
    ensure_dir(json_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    def _fmt(v, pct=False):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        return f"{v:.1%}" if pct else f"{v:.4g}"

    md = [
        "# Method C — Paper Evidence Summary",
        "",
        "## Primary (17 stocks, 2024 test, full ELM-MA + LLM)",
        "",
        f"- Universe: {primary['universe']}",
        f"- IC_cs: **{_fmt(primary.get('ic_cs'))}** | RankIC: **{_fmt(primary.get('rank_ic'))}**",
        f"- Direction ACC: **{_fmt(primary.get('direction_acc'), pct=True)}** | MCC: **{_fmt(primary.get('mcc'))}**",
        f"- Sharpe: **{_fmt(primary.get('sharpe'))}** | MDD: **{_fmt(primary.get('mdd'))}**",
        f"- Decile spread: **{_fmt(primary.get('decile_spread_mean'))}** | L/S Sharpe: **{_fmt(primary.get('ls_alpha_sharpe'))}**",
        f"- vs numeric_only Δ L/S Sharpe: **{_fmt(primary.get('vs_numeric_only_ls_sharpe_delta'))}**",
        "",
        "## Robustness (CSI300 numeric rolling, 2015+)",
        "",
        f"- Symbols: **{robustness.get('n_symbols')}** | Windows: **{robustness.get('n_windows')}**",
        f"- Mean window IC_cs: **{robustness.get('mean_window_ic_cs')}** (ACT LightGBM ref: {robustness.get('act_lightgbm_ic_cs_ref')})",
        f"- Pooled Sharpe (signal / decile L-S): **{robustness.get('pooled_sharpe_signal')}** / **{robustness.get('pooled_sharpe_decile_ls')}**",
        f"- Buy & Hold Sharpe: **{robustness.get('buy_hold_sharpe')}**",
        "",
        "## Supported claims",
        "",
    ]
    md += [f"- {c}" for c in claims_ok]
    md += ["", "## Do NOT claim", ""]
    md += [f"- {c}" for c in claims_avoid]
    md += ["", "## Limitations", ""]
    md += [f"- {l}" for l in limitations]
    md += ["", "## Tables to cite", "",
           "- `outputs/tables/table9_mini_benchmark.md` — ACT/StockMem metrics",
           "- `outputs/tables/table11_decile_alpha.md` — decile / L-S alpha",
           "- `outputs/tables/table3_ablation.md` — agent ablation",
           "- `outputs/tables/table10_rolling_benchmark.md` — CSI300 robustness",
           ""]

    md_path = out_dir / "method_c_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    log.info("wrote %s and %s", md_path, json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
