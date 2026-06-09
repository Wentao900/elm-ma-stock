"""
scripts/06_run_ablation.py

Run all variants declared in configs/ablation.yaml (spec §8.1).

For each variant, toggles agent.enable / coordinator.mode / λ / μ, then writes
outputs/predictions/ablation/<variant>/elm_ma_h<H>.parquet
outputs/agent_logs/ablation/<variant>/elm_ma_h<H>.parquet
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import copy
import importlib.util
from pathlib import Path

from src.utils import get_logger, load_yaml

log = get_logger("scripts.06_run_ablation")

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_ma_runner", ROOT / "05_run_multi_agent.py")
_ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ma)   # type: ignore[arg-type]


def _apply_variant(base_cfg: dict, variant: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    a = cfg["agents"]
    name = variant.get("name", "")
    if not variant.get("use_numerical", True) or variant.get("drop_agent") == "numerical":
        a["numerical"]["enable"] = False
    if not variant.get("use_event", True):
        a["event"]["enable"] = False
    if not variant.get("use_memory", True):
        a["memory_lag"]["enable"] = False
    if not variant.get("use_risk", True):
        a["risk"]["enable"] = False
    if "causal_memory" in variant:
        a["memory_lag"].setdefault("outcome_aggregation", {})["causal_enable"] = bool(variant["causal_memory"])
    if name in {"no_conflict", "no_conflict_penalty"} or not variant.get("use_conflict_penalty", True):
        a["coordinator"]["lambda_conflict"] = 0.0
    coord = variant.get("coordinator")
    if name == "simple_vote":
        coord = "vote"
    if coord == "single":
        a["coordinator"]["mode"] = "single"
        a["coordinator"]["lambda_conflict"] = 0.0
        a["coordinator"]["mu_risk"] = 0.0
    elif coord == "vote":
        a["coordinator"]["mode"] = "vote"
        a["coordinator"]["lambda_conflict"] = 0.0
    elif coord == "conflict_aware":
        a["coordinator"]["mode"] = "conflict_aware"
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation.yaml")
    ap.add_argument("--agent_config", default="configs/agent.yaml")
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--variants", nargs="*", default=None,
                    help="subset of variant names (default: all in config)")
    ap.add_argument("--horizons", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--predictions_dir", default="outputs/predictions/ablation")
    ap.add_argument("--agent_logs_dir", default="outputs/agent_logs/ablation")
    ap.add_argument("--backtest", action="store_true",
                    help="run 07_run_backtest after each variant")
    args = ap.parse_args()

    ab_cfg = load_yaml(args.config)
    base_agent_cfg = load_yaml(args.agent_config)
    data_cfg = load_yaml(args.data_config)

    horizons = args.horizons or ab_cfg.get("horizons", [5])
    seeds = args.seeds or ab_cfg.get("seeds", [42])
    variant_filter = set(args.variants) if args.variants else None

    for variant in ab_cfg["variants"]:
        name = variant["name"]
        if variant_filter and name not in variant_filter:
            continue
        agent_cfg = _apply_variant(base_agent_cfg, variant)
        for h in horizons:
            for seed in seeds:
                v_cfg = copy.deepcopy(agent_cfg)
                v_cfg["paths"]["predictions"] = str(Path(args.predictions_dir) / name)
                v_cfg["paths"]["agent_logs"]  = str(Path(args.agent_logs_dir) / name)
                try:
                    log.info("variant=%s h=%d seed=%d", name, h, seed)
                    _ma._run_for_horizon(h, v_cfg, data_cfg, seed=seed)
                except Exception as exc:
                    log.error("variant %s h=%d failed: %s", name, h, exc)

    if args.backtest:
        import subprocess
        import sys
        subprocess.run([sys.executable, str(ROOT / "07_run_backtest.py")], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
