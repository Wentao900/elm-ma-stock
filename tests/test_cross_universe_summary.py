from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    path = scripts_dir / "46_summarize_cross_universe_method_comparison.py"
    spec = importlib.util.spec_from_file_location("cross_universe_summary_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


m = _load_module()


def _write_rankic_csv(path: Path, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "split": split,
                "model": "qlib_alpha158",
                "scope": "scope_all",
                "n_rows": 10,
                "n_days": 5,
                "base_rankic_mean": 0.01,
                "model_rankic_mean": 0.01,
                "delta_rankic_mean": 0.0,
            },
            {
                "split": split,
                "model": "residual_rank_tcn",
                "scope": "scope_all",
                "n_rows": 10,
                "n_days": 5,
                "base_rankic_mean": 0.01,
                "model_rankic_mean": 0.02,
                "delta_rankic_mean": 0.01,
            },
        ]
    ).to_csv(path, index=False)


def _write_portfolio_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "model": "residual_rank_tcn",
                "scope": "scope_all",
                "cost_bps": 10,
                "n_days": 5,
                "gross_return": 0.1,
                "net_return": 0.08,
                "sharpe": 1.2,
                "max_drawdown": 0.05,
                "hit_rate": 0.6,
            }
        ]
    ).to_csv(path, index=False)


def test_collect_rows_uses_original_base_and_renames_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_rankic_csv(tmp_path / "results/csi500_original/residual_rank_tcn_eval_h5.csv", "purged_walk_forward")
    _write_rankic_csv(tmp_path / "results/csi500_original/residual_rank_tcn_frozen_2024_h5.csv", "frozen_2024")

    rankic, artifacts = m.collect_rows(["csi500"], ["residual_rank_tcn_original"], 5, "rankic")

    assert not rankic.empty
    assert "residual_rank_tcn_original" in set(rankic["family"])
    assert "residual_rank_tcn_original" in set(rankic["model"])
    assert "residual_rank_tcn" not in set(rankic.loc[rankic["model"] != "qlib_alpha158", "model"])
    assert rankic["source_path"].str.contains("results/csi500_original/").all()
    assert set(artifacts["status"]) == {"ok"}


def test_main_defaults_include_original_family(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_rankic_csv(tmp_path / "results/csi500_original/residual_rank_tcn_eval_h5.csv", "purged_walk_forward")
    _write_rankic_csv(tmp_path / "results/csi500_original/residual_rank_tcn_frozen_2024_h5.csv", "frozen_2024")
    _write_portfolio_csv(tmp_path / "results/csi500_original/residual_rank_tcn_portfolio_h5.csv")

    output_prefix = tmp_path / "results/summary_h5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "46_summarize_cross_universe_method_comparison.py",
            "--output-prefix",
            str(output_prefix),
        ],
    )

    assert m.main() == 0

    headline = pd.read_csv(tmp_path / "results/summary_h5_headline.csv")
    artifacts = pd.read_csv(tmp_path / "results/summary_h5_artifacts.csv")

    assert "residual_rank_tcn_original" in set(headline["family"])
    assert "residual_rank_tcn_original" in set(headline["model"])
    assert (
        (artifacts["family"] == "residual_rank_tcn_original") &
        (artifacts["status"] == "ok")
    ).any()
