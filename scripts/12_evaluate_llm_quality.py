"""
scripts/12_evaluate_llm_quality.py  (V3, spec §16.3)

Compare the LLM event table against a hand-labelled gold parquet (same schema
as event_table_llm.parquet) and write quality metrics + per-class report.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.llm_quality import llm_structuring_quality, per_class_report
from src.utils import ensure_dir, get_logger

log = get_logger("scripts.12_evaluate_llm_quality")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicted", required=True,
                    help="event_table_llm.parquet (machine-generated)")
    ap.add_argument("--gold", required=True,
                    help="hand-labelled gold parquet with same schema")
    ap.add_argument("--output_dir", default="outputs/metrics")
    args = ap.parse_args()

    pred = pd.read_parquet(args.predicted)
    gold = pd.read_parquet(args.gold)
    log.info("evaluating %d predictions against %d gold rows", len(pred), len(gold))

    metrics = llm_structuring_quality(pred, gold)
    log.info("coverage=%.3f  event_type_acc=%.3f  impact_direction_kappa=%.3f",
             metrics.get("coverage", 0.0),
             metrics.get("event_type_acc", float("nan")),
             metrics.get("impact_direction_kappa", float("nan")))

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir / ".keep")
    with open(out_dir / "llm_structuring_quality.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    for field in ("event_type", "impact_direction", "impact_horizon", "sentiment"):
        report = per_class_report(pred, gold, field=field)
        if not report.empty:
            report.to_csv(out_dir / f"llm_per_class_{field}.csv", index=False)
            log.info("per-class %s → %d classes", field, len(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
