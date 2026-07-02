from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, load_yaml


@dataclass(frozen=True)
class Job:
    name: str
    runner: str
    result_prefix: str
    description: str


SUITES: dict[str, list[Job]] = {
    "paper_main": [
        Job(
            name="price_lambdamart_alpha158_like",
            runner="price_lambdamart",
            result_prefix="price_lambdamart",
            description="Price-only LambdaMART baseline",
        ),
        Job(
            name="residual_rank_tcn_price_only",
            runner="residual_rank_deep",
            result_prefix="residual_rank_tcn_price_only",
            description="Residual rank TCN baseline",
        ),
        Job(
            name="residual_rank_tcn_event_memory_curriculum",
            runner="residual_rank_deep",
            result_prefix="residual_rank_tcn_event_memory_curriculum",
            description="Event-memory TCN baseline",
        ),
        Job(
            name="residual_rank_counterfactual_case_proto_eventmeta_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_counterfactual_case_proto_eventmeta_l200",
            description="Proto + event meta",
        ),
        Job(
            name="residual_rank_counterfactual_case_proto_eventmeta_qg_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_counterfactual_case_proto_eventmeta_qg_l200",
            description="Proto + event meta + quality gate",
        ),
        Job(
            name="residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200",
            description="Proto + event meta + quality gate + uncertainty",
        ),
    ],
    "paper_extended": [
        Job(
            name="residual_rank_counterfactual_case_encoder_eventmeta_gate_full_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_counterfactual_case_encoder_eventmeta_gate_full_l200",
            description="Heavy token-level counterfactual encoder",
        ),
        Job(
            name="residual_rank_counterfactual_case_proto_eventmeta_qg_plus_eventscope_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_counterfactual_case_proto_eventmeta_qg_plus_eventscope_l200",
            description="QG+ with event-only activation",
        ),
        Job(
            name="residual_rank_dynamic_patchtst_case_proto_eventmeta_l200",
            runner="residual_rank_deep",
            result_prefix="residual_rank_dynamic_patchtst_case_proto_eventmeta_l200",
            description="Dynamic PatchTST proto variant",
        ),
    ],
}


def _results_dir(cfg_path: str, universe: str) -> Path:
    cfg = load_yaml(cfg_path)
    raw = cfg.get("paths", {}).get("results_dir", "results/{universe}")
    return Path(str(raw).format(universe=universe))


def _eval_paths(results_dir: Path, prefix: str, horizon: int) -> tuple[Path, Path]:
    return (
        results_dir / f"{prefix}_eval_h{horizon}.csv",
        results_dir / f"{prefix}_frozen_2024_h{horizon}.csv",
    )


def _job_done(results_dir: Path, job: Job, horizon: int) -> bool:
    eval_path, frozen_path = _eval_paths(results_dir, job.result_prefix, horizon)
    return eval_path.exists() and frozen_path.exists()


def _log(msg: str, log_path: Path | None = None) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        ensure_dir(log_path)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

def _run(cmd: list[str], cwd: Path, log_path: Path | None = None, prefix: str | None = None) -> None:
    tag = prefix or "run"
    started = time.time()
    _log(f"[{tag}] start cmd={' '.join(cmd)}", log_path)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip("\n")
        if text:
            _log(f"[{tag}] {text}", log_path)
    ret = proc.wait()
    elapsed = time.time() - started
    if ret != 0:
        _log(f"[{tag}] failed exit_code={ret} elapsed_sec={elapsed:.1f}", log_path)
        raise subprocess.CalledProcessError(ret, cmd)
    _log(f"[{tag}] done elapsed_sec={elapsed:.1f}", log_path)


def _safe_float(v: object) -> float | None:
    try:
        out = float(v)
    except Exception:
        return None
    if pd.isna(out):
        return None
    return out


def _pick_row(df: pd.DataFrame, model_name: str, scope: str) -> dict[str, object]:
    if df.empty or "model" not in df.columns:
        return {}
    if "scope" not in df.columns:
        if scope != "scope_all":
            return {}
        sub = df[df["model"] == model_name]
    else:
        sub = df[(df["model"] == model_name) & (df["scope"] == scope)]
    if sub.empty:
        return {}
    return sub.iloc[0].to_dict()


def _collect_rows(results_dir: Path, jobs: list[Job], horizon: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scopes = ["scope_all", "scope_event", "scope_reliable_event"]
    for job in jobs:
        eval_path, frozen_path = _eval_paths(results_dir, job.result_prefix, horizon)
        if not eval_path.exists():
            continue
        eval_df = pd.read_csv(eval_path)
        frozen_df = pd.read_csv(frozen_path) if frozen_path.exists() else pd.DataFrame()
        for scope in scopes:
            eval_row = _pick_row(eval_df, job.name if job.runner == "residual_rank_deep" else "price_lambdamart_alpha158_like", scope)
            frozen_row = _pick_row(frozen_df, job.name if job.runner == "residual_rank_deep" else "price_lambdamart_alpha158_like", scope)
            rows.append(
                {
                    "experiment": job.name,
                    "description": job.description,
                    "scope": scope,
                    "wf_delta_rankic_mean": _safe_float(eval_row.get("delta_rankic_mean")),
                    "wf_model_rankic_mean": _safe_float(eval_row.get("model_rankic_mean")),
                    "wf_nw_p": _safe_float(eval_row.get("nw_p")),
                    "wf_ci_low": _safe_float(eval_row.get("bootstrap_ci_low")),
                    "wf_ci_high": _safe_float(eval_row.get("bootstrap_ci_high")),
                    "frozen_delta_rankic_mean": _safe_float(frozen_row.get("delta_rankic_mean")),
                    "frozen_model_rankic_mean": _safe_float(frozen_row.get("model_rankic_mean")),
                    "frozen_nw_p": _safe_float(frozen_row.get("nw_p")),
                }
            )
    return pd.DataFrame(rows)


def _fmt(v: object, digits: int = 6) -> str:
    x = _safe_float(v)
    if x is None:
        return "NA"
    return f"{x:.{digits}f}"


def _best_experiment(summary: pd.DataFrame, scope: str = "scope_all") -> str | None:
    sub = summary[summary["scope"] == scope].copy()
    if sub.empty or "wf_delta_rankic_mean" not in sub.columns:
        return None
    sub = sub.dropna(subset=["wf_delta_rankic_mean"])
    if sub.empty:
        return None
    return str(sub.sort_values("wf_delta_rankic_mean", ascending=False).iloc[0]["experiment"])


def _write_report(summary: pd.DataFrame, output_csv: Path, output_md: Path, suite_name: str, universe: str, horizon: int) -> None:
    ensure_dir(output_csv)
    summary.to_csv(output_csv, index=False)

    main_cols = [
        "experiment",
        "description",
        "scope",
        "wf_delta_rankic_mean",
        "wf_model_rankic_mean",
        "wf_nw_p",
        "frozen_delta_rankic_mean",
        "frozen_model_rankic_mean",
        "frozen_nw_p",
    ]
    report_lines = [
        f"# Paper Experiment Suite Report: {suite_name}",
        "",
        f"- Universe: `{universe}`",
        f"- Horizon: `{horizon}`",
        f"- Best walk-forward scope_all variant: `{_best_experiment(summary, 'scope_all') or 'NA'}`",
        f"- Best walk-forward scope_event variant: `{_best_experiment(summary, 'scope_event') or 'NA'}`",
        "",
        "## Main Summary",
        summary[main_cols].to_markdown(index=False) if not summary.empty else "_No completed experiment rows._",
        "",
    ]

    for scope in ["scope_all", "scope_event", "scope_reliable_event"]:
        sub = summary[summary["scope"] == scope].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("wf_delta_rankic_mean", ascending=False, na_position="last")
        report_lines.extend(
            [
                f"## {scope}",
                sub[main_cols].to_markdown(index=False),
                "",
            ]
        )

    output_md.write_text("\n".join(report_lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_revision_cross_universe.yaml")
    ap.add_argument("--universe", default="csi300", choices=["csi300", "csi500", "csi1000"])
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--suite", default="paper_main", choices=sorted(SUITES))
    ap.add_argument("--include-extended", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_dir = _results_dir(args.config, args.universe)
    log_path = results_dir / f"paper_experiment_suite_{args.suite}_h{args.horizon}.log"
    suite_jobs = list(SUITES[args.suite])
    if args.include_extended:
        suite_jobs.extend(SUITES["paper_extended"])
    _log(
        f"suite={args.suite} universe={args.universe} horizon={args.horizon} total_jobs={len(suite_jobs)} report_only={args.report_only} skip_existing={args.skip_existing}",
        log_path,
    )

    if not args.report_only:
        pending_jobs: list[Job] = []
        for idx, job in enumerate(suite_jobs, start=1):
            done = _job_done(results_dir, job, args.horizon)
            if args.skip_existing and done:
                _log(f"[{idx}/{len(suite_jobs)}] skip existing job={job.name} desc={job.description}", log_path)
                continue
            pending_jobs.append(job)

        _log(f"pending_jobs={len(pending_jobs)}", log_path)
        for run_idx, job in enumerate(pending_jobs, start=1):
            _log(f"[{run_idx}/{len(pending_jobs)}] start job={job.name} runner={job.runner} desc={job.description}", log_path)
            if job.runner == "price_lambdamart":
                cmd = [
                    sys.executable,
                    "scripts/42_run_price_lambdamart_backbone.py",
                    "--config",
                    args.config,
                    "--universe",
                    args.universe,
                    "--horizon",
                    str(args.horizon),
                ]
            elif job.runner == "residual_rank_deep":
                cmd = [
                    sys.executable,
                    "scripts/48_run_residual_rank_deep_experiments.py",
                    "--config",
                    args.config,
                    "--universe",
                    args.universe,
                    "--horizons",
                    str(args.horizon),
                    "--experiments",
                    job.name,
                ]
            else:
                raise ValueError(f"unknown runner: {job.runner}")
            _run(cmd, repo_root, log_path=log_path, prefix=job.name)
            eval_path, frozen_path = _eval_paths(results_dir, job.result_prefix, args.horizon)
            _log(
                f"[{run_idx}/{len(pending_jobs)}] finished job={job.name} eval={eval_path} frozen={frozen_path}",
                log_path,
            )

    summary = _collect_rows(results_dir, suite_jobs, args.horizon)
    stem = f"paper_experiment_suite_{args.suite}_h{args.horizon}"
    output_csv = results_dir / f"{stem}.csv"
    output_md = results_dir / f"{stem}.md"
    _write_report(summary, output_csv, output_md, args.suite, args.universe, args.horizon)
    _log(f"report_csv={output_csv}", log_path)
    _log(f"report_md={output_md}", log_path)
    _log("suite_done", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
