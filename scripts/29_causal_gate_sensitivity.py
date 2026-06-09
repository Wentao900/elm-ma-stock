"""Sensitivity analysis for validation-fixed causal-validity gates."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantiles", nargs="+", type=float, default=[0.5, 0.75, 0.9])
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--output", default="outputs/metrics/causal_gate_sensitivity_h5.csv")
    ap.add_argument("--json-output", default="outputs/metrics/causal_gate_sensitivity_h5.json")
    args = ap.parse_args()

    rows = []
    for q in args.quantiles:
        tag = str(q).replace(".", "p")
        pred_out = f"outputs/predictions/elm_ma_h{args.horizon}__causal_gated_q{tag}.parquet"
        metrics_out = f"outputs/metrics/causal_gated_elm_ma_h{args.horizon}_q{tag}.json"
        cmd = [
            sys.executable,
            "scripts/27_run_causal_gated_elm_ma.py",
            "--horizon", str(args.horizon),
            "--threshold-quantile", str(q),
            "--output", pred_out,
            "--metrics-out", metrics_out,
        ]
        subprocess.run(cmd, check=True)
        with open(metrics_out, "r", encoding="utf-8") as f:
            m = json.load(f)
        rows.append({
            "threshold_quantile": q,
            "threshold": m.get("causal_validity_threshold"),
            "gate_coverage": m.get("gate_coverage"),
            "ic": m.get("ic"),
            "rank_ic": m.get("rank_ic"),
            "direction_acc": m.get("direction_acc"),
            "mcc": m.get("mcc"),
            "sharpe": m.get("sharpe"),
            "ls_alpha_sharpe": m.get("ls_alpha_sharpe"),
            "output_prediction": pred_out,
        })

    out = pd.DataFrame(rows).sort_values("threshold_quantile")
    ensure_dir(args.output)
    out.to_csv(args.output, index=False)
    Path(args.json_output).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    md = Path(args.output).with_suffix(".md")
    md.write_text(out.to_markdown(index=False) if hasattr(out, "to_markdown") else out.to_string(index=False), encoding="utf-8")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
