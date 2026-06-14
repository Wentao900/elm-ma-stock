"""Generate reviewer-suite figures from saved CSV metrics."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

log = get_logger("scripts.32_make_reviewer_figures")


def _save_bar(df: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    ensure_dir(out)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = df["experiment_id"].astype(str)
    y = pd.to_numeric(df["mean"], errors="coerce")
    low = y - pd.to_numeric(df["bootstrap_ci_low"], errors="coerce")
    high = pd.to_numeric(df["bootstrap_ci_high"], errors="coerce") - y
    ax.bar(labels, y, yerr=[low.clip(lower=0), high.clip(lower=0)], capsize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("Daily delta")
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _save_cost(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    ensure_dir(out)
    fig, ax = plt.subplots(figsize=(8, 4))
    for model, g in df.groupby("model"):
        g = g.sort_values("cost_bps")
        ax.plot(g["cost_bps"], g["sharpe"], marker="o", label=model)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cost (bps)")
    ax.set_ylabel("Sharpe")
    ax.set_title("Trading cost sensitivity")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", default="outputs/metrics")
    ap.add_argument("--output-dir", default="outputs/figures")
    ap.add_argument("--tag", default="reviewer")
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()

    metrics_dir = Path(args.metrics_dir)
    out_dir = Path(args.output_dir)
    tag = f"_{args.tag}" if args.tag else ""
    stats_path = metrics_dir / f"residual_memory_statistics_h{args.horizon}{tag}.csv"
    heldout_path = metrics_dir / f"residual_memory_2024_heldout_statistics_h{args.horizon}{tag}.csv"
    cost_path = metrics_dir / f"residual_memory_cost_sweep_h{args.horizon}{tag}.csv"
    if stats_path.exists():
        df = pd.read_csv(stats_path)
        sub = df[(df["bucket"] == "all") & (df["metric"] == "delta_rankic")].copy()
        if not sub.empty:
            _save_bar(sub, out_dir / f"fig_reviewer_ablation_rankic_h{args.horizon}{tag}.png", "Ablation delta RankIC")
    if heldout_path.exists():
        df = pd.read_csv(heldout_path)
        sub = df[(df["bucket"] == "all") & (df["metric"] == "delta_rankic")].copy()
        if not sub.empty:
            _save_bar(sub, out_dir / f"fig_reviewer_2024_rankic_h{args.horizon}{tag}.png", "2024 heldout delta RankIC")
    if cost_path.exists():
        cost = pd.read_csv(cost_path)
        if not cost.empty:
            _save_cost(cost, out_dir / f"fig_reviewer_cost_sensitivity_h{args.horizon}{tag}.png")
    log.info("reviewer figures written under %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
