"""Utilities for event-conditional residual-memory experiment revisions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.eval.statistical_tests import benjamini_hochberg, infer_daily_delta
from src.eval.trading_metrics import cumulative_return, max_drawdown, sharpe_ratio
from src.utils import ensure_dir

NUMERIC_FEATURES = [
    "memory_residual",
    "memory_confidence",
    "mean_similarity",
    "n_matches",
    "residual_tstat",
    "abs_residual_tstat",
    "residual_effective_n",
    "log_effective_n",
    "residual_significant_float",
    "high_quality_float",
    "event_confidence",
    "direction_strength",
    "base_pred",
    "base_percentile",
]
CATEGORICAL_FEATURES = ["event_type", "impact_direction", "impact_horizon"]
SCOPE_ORDER = [
    "scope_all",
    "scope_event",
    "scope_reliable_event",
    "scope_activated",
    "scope_earnings",
    "scope_mid_4_10d",
    "scope_event_not_activated",
]


@dataclass
class FittedModel:
    estimator: Any
    numeric_features: list[str]
    categorical_features: list[str]
    fallback_value: float | None = None


def write_table(df: pd.DataFrame, csv_path: str | Path, md_path: str | Path | None = None) -> None:
    csv_path = Path(csv_path)
    ensure_dir(csv_path)
    df.to_csv(csv_path, index=False)
    if md_path is not None:
        md_path = Path(md_path)
        ensure_dir(md_path)
        text = df.to_markdown(index=False) if not df.empty else "_No rows._\n"
        md_path.write_text(text + "\n", encoding="utf-8")


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path)
    df.to_parquet(path, index=False)


def normalise_prediction(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"]).dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    tgt = f"target_ret_{horizon}d"
    if "target" not in out.columns and tgt in out.columns:
        out = out.rename(columns={tgt: "target"})
    if "target" not in out.columns:
        raise ValueError("prediction frame must include target or target_ret_{horizon}d")
    if "y_pred" not in out.columns:
        raise ValueError("prediction frame must include y_pred")
    out["target"] = pd.to_numeric(out["target"], errors="coerce")
    out["y_pred"] = pd.to_numeric(out["y_pred"], errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan).dropna(subset=["datetime", "instrument", "target", "y_pred"]).drop_duplicates(["datetime", "instrument"], keep="last")


def load_prediction(path: str | Path, horizon: int) -> pd.DataFrame:
    return normalise_prediction(pd.read_parquet(path), horizon)


def _bool_col(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index)
    return df[col].fillna(default).eq(True)


def _num_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def _str_col(df: pd.DataFrame, col: str, default: str = "unknown") -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].fillna(default).astype(str)


def add_metadata_defaults(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["memory_residual", "memory_confidence", "mean_similarity", "n_matches", "residual_tstat", "residual_effective_n"]:
        out[col] = _num_col(out, col)
    for col in ["residual_significant", "activated", "high_quality"]:
        out[col] = _bool_col(out, col)
    for col in ["event_type", "impact_direction", "impact_horizon"]:
        out[col] = _str_col(out, col)
    for col in ["min_memory_outcome_available_date", "max_memory_outcome_available_date"]:
        if col not in out.columns:
            out[col] = pd.NaT
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.normalize()
    if "qlib_pred" not in out.columns:
        if "base_pred" in out.columns:
            out["qlib_pred"] = out["base_pred"]
        else:
            out["qlib_pred"] = out["y_pred"]
    fallback_pred = out["base_pred"] if "base_pred" in out.columns else out.get("y_pred", pd.Series(0.0, index=out.index))
    out["qlib_pred"] = pd.to_numeric(out["qlib_pred"], errors="coerce").fillna(fallback_pred)
    return out


def align_base_variant(base: pd.DataFrame, variant: pd.DataFrame, *, model_name: str, horizon: int) -> pd.DataFrame:
    b = normalise_prediction(base, horizon)[["datetime", "instrument", "target", "y_pred"]].rename(columns={"y_pred": "base_pred"})
    v = add_metadata_defaults(normalise_prediction(variant, horizon)).rename(columns={"y_pred": "model_pred"})
    keep = [
        "datetime", "instrument", "model_pred", "qlib_pred", "memory_residual", "memory_confidence", "mean_similarity",
        "n_matches", "residual_tstat", "residual_effective_n", "residual_significant", "activated", "high_quality",
        "event_type", "impact_direction", "impact_horizon", "min_memory_outcome_available_date", "max_memory_outcome_available_date",
    ]
    out = b.merge(v[[c for c in keep if c in v.columns]], on=["datetime", "instrument"], how="inner")
    out["model"] = model_name
    out["horizon"] = horizon
    out["qlib_pred"] = pd.to_numeric(out.get("qlib_pred", out["base_pred"]), errors="coerce").fillna(out["base_pred"])
    return add_scope_columns(add_derived_features(out))


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_metadata_defaults(df)
    out["base_pred"] = pd.to_numeric(out.get("base_pred", out["qlib_pred"]), errors="coerce").fillna(out["qlib_pred"])
    out["abs_residual_tstat"] = out["residual_tstat"].abs()
    out["log_effective_n"] = np.log1p(out["residual_effective_n"].clip(lower=0.0))
    out["residual_significant_float"] = out["residual_significant"].astype(float)
    out["high_quality_float"] = out["high_quality"].astype(float)
    out["event_confidence"] = _num_col(out, "event_confidence", np.nan).fillna(out["memory_confidence"])
    directional = ~out["impact_direction"].str.lower().isin(["unknown", "neutral", "mixed", "none", "0"])
    out["direction_strength"] = np.where(directional, 1.0, 0.0)
    out["base_percentile"] = out.groupby("datetime")["base_pred"].rank(method="average", pct=True).fillna(0.5)
    out["base_rank_score"] = out.groupby("datetime")["base_pred"].transform(daily_zscore)
    out["memory_rank_score"] = out.groupby("datetime")["memory_residual"].transform(daily_rank_score)
    return out


def add_scope_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = add_metadata_defaults(df)
    event_type = out["event_type"].str.lower()
    impact_horizon = out["impact_horizon"].str.lower()
    has_event_meta = ~(event_type.isin(["", "none", "nan", "unknown"]))
    has_memory = out["n_matches"] > 0
    out["scope_all"] = True
    out["scope_event"] = has_event_meta | has_memory
    allowed_event = ~event_type.isin(["risk_event", "other", "unknown", "", "none", "nan"])
    allowed_horizon = impact_horizon.isin(["mid_4_10d", "short_1_3d", "intraday"])
    preferred_lag = impact_horizon.eq("mid_4_10d") | event_type.isin(["earnings", "litigation"])
    strong_evidence = (out["residual_tstat"].abs() >= 2.5) | (out["memory_confidence"] >= 0.30)
    out["scope_reliable_event"] = out["high_quality"] & out["residual_significant"] & allowed_event & allowed_horizon & preferred_lag & strong_evidence
    if "lambda" in out.columns:
        out["scope_activated"] = pd.to_numeric(out["lambda"], errors="coerce").fillna(0.0) > 0.0
    else:
        out["scope_activated"] = out["activated"]
    out["scope_earnings"] = event_type.str.contains("earn|performance|profit|result", regex=True, na=False)
    out["scope_mid_4_10d"] = impact_horizon.eq("mid_4_10d")
    out["scope_event_not_activated"] = out["scope_event"] & ~out["scope_activated"]
    return out


def daily_zscore(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    std = float(vals.std(ddof=0))
    if std < 1e-12:
        return vals * 0.0
    return (vals - float(vals.mean())) / std


def daily_rank_score(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").fillna(0.0)
    if vals.nunique(dropna=False) <= 1:
        return vals * 0.0
    return vals.rank(method="average", pct=True) * 2.0 - 1.0


def _rankic_frame(df: pd.DataFrame, pred_col: str, min_rows: int) -> pd.Series:
    vals = {}
    for dt, g in df.groupby("datetime"):
        g = g.dropna(subset=["target", pred_col])
        if len(g) < min_rows:
            continue
        corr = g["target"].corr(g[pred_col], method="spearman")
        if pd.notna(corr):
            vals[pd.Timestamp(dt)] = float(corr)
    return pd.Series(vals, dtype=float).sort_index()


def daily_rankic_delta(df: pd.DataFrame, *, pred_col: str = "model_pred", min_rows: int = 3) -> pd.DataFrame:
    base = _rankic_frame(df, "base_pred", min_rows)
    model = _rankic_frame(df, pred_col, min_rows)
    aligned = pd.DataFrame({"base_rankic": base, "model_rankic": model}).dropna()
    aligned["delta_rankic"] = aligned["model_rankic"] - aligned["base_rankic"]
    aligned.index.name = "datetime"
    return aligned.reset_index()


def rankic_summary_row(
    df: pd.DataFrame,
    *,
    model: str,
    scope: str,
    pred_col: str = "model_pred",
    horizon: int,
    cfg: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    min_rows = int(cfg.get("min_rows", 3))
    work = df.loc[df[scope].eq(True)].copy() if scope in df.columns else df.iloc[0:0].copy()
    daily = daily_rankic_delta(work, pred_col=pred_col, min_rows=min_rows)
    lag = cfg.get("newey_west_lag")
    lag = max(horizon - 1, 0) if lag is None else int(lag)
    block_size = cfg.get("block_size")
    block_size = horizon + 5 if block_size is None else int(block_size)
    inf = infer_daily_delta(
        daily["delta_rankic"] if not daily.empty else [],
        nw_lag=lag,
        block_size=block_size,
        num_bootstrap=int(cfg.get("bootstrap_samples", 500)),
        num_permutations=int(cfg.get("permutations", 500)),
        seed=int(cfg.get("seed", 42)),
    )
    return {
        "horizon": horizon,
        "split": split,
        "model": model,
        "scope": scope,
        "n_rows": int(len(work)),
        "n_days": int(inf.n),
        "base_rankic_mean": float(daily["base_rankic"].mean()) if not daily.empty else float("nan"),
        "overlay_rankic_mean": float(daily["model_rankic"].mean()) if not daily.empty else float("nan"),
        "delta_rankic_mean": inf.mean,
        "nw_t": inf.nw_t,
        "nw_p": inf.nw_p,
        "bootstrap_ci_low": inf.bootstrap_ci_low,
        "bootstrap_ci_high": inf.bootstrap_ci_high,
        "sign_p": inf.sign_p,
        "perm_p": inf.perm_p,
        "date_start": str(work["datetime"].min().date()) if not work.empty else "",
        "date_end": str(work["datetime"].max().date()) if not work.empty else "",
    }


def evaluate_rankic_table(frames: dict[str, pd.DataFrame], *, horizon: int, cfg: dict[str, Any], split: str) -> pd.DataFrame:
    rows = []
    rankic_cfg = dict(cfg)
    rankic_cfg.setdefault("seed", cfg.get("seed", 42))
    for model, df in frames.items():
        scoped = add_scope_columns(add_derived_features(df))
        for scope in SCOPE_ORDER:
            rows.append(rankic_summary_row(scoped, model=model, scope=scope, horizon=horizon, cfg=rankic_cfg, split=split))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = benjamini_hochberg(out["nw_p"].to_numpy())
        out["scope"] = pd.Categorical(out["scope"], SCOPE_ORDER, ordered=True)
        out = out.sort_values(["split", "model", "scope"]).reset_index(drop=True)
        out["scope"] = out["scope"].astype(str)
    return out


def filter_dates(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if start:
        out = out[out["datetime"] >= pd.Timestamp(start)]
    if end:
        out = out[out["datetime"] <= pd.Timestamp(end)]
    return out.copy()


def _sigmoid(x: pd.Series | np.ndarray) -> np.ndarray:
    vals = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(vals, -50.0, 50.0)))


def apply_rule_continuous_gate(df: pd.DataFrame, coeffs: dict[str, float]) -> pd.DataFrame:
    out = add_derived_features(df)
    score = (
        float(coeffs.get("intercept", 0.0))
        + float(coeffs.get("abs_tstat", 0.0)) * out["abs_residual_tstat"]
        + float(coeffs.get("memory_confidence", 0.0)) * out["memory_confidence"]
        + float(coeffs.get("log_effective_n", 0.0)) * out["log_effective_n"]
        + float(coeffs.get("event_confidence", 0.0)) * out["event_confidence"]
        + float(coeffs.get("direction_strength", 0.0)) * out["direction_strength"]
    )
    out["lambda"] = _sigmoid(score)
    out["model_pred"] = out["base_rank_score"] + out["lambda"] * out["memory_rank_score"]
    out["model"] = "rule_continuous_gate"
    return add_scope_columns(out)


def apply_tiered_gate(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = add_derived_features(df)
    strong = (
        out["high_quality"]
        & (out["residual_effective_n"] >= float(cfg.get("min_effective_n", 3.0)))
        & ((out["abs_residual_tstat"] >= float(cfg.get("strong_abs_tstat", 2.5))) | (out["memory_confidence"] >= float(cfg.get("strong_confidence", 0.30))))
    )
    medium = (
        out["high_quality"]
        & (out["residual_effective_n"] >= float(cfg.get("min_effective_n", 3.0)))
        & ((out["abs_residual_tstat"] >= float(cfg.get("medium_abs_tstat", 1.5))) | (out["memory_confidence"] >= float(cfg.get("medium_confidence", 0.15))))
    )
    out["lambda"] = np.where(strong, float(cfg.get("strong_lambda", 1.0)), np.where(medium, float(cfg.get("medium_lambda", 0.5)), float(cfg.get("weak_lambda", 0.0))))
    out["model_pred"] = out["base_rank_score"] + out["lambda"] * out["memory_rank_score"]
    out["model"] = "tiered_gate"
    return add_scope_columns(out)


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = add_derived_features(df)
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return out[cols].copy()


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def fit_calibrated_gate(train_df: pd.DataFrame, *, min_rows: int = 20, max_iter: int = 1000) -> FittedModel:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred", "model_pred"])
    overlay_abs = (train["target"] - train["model_pred"]).abs()
    base_abs = (train["target"] - train["base_pred"]).abs()
    y = (overlay_abs < base_abs).astype(int)
    if len(train) < min_rows or y.nunique() < 2:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=float(y.mean()) if len(y) else 0.0)
    estimator = Pipeline([
        ("prep", _preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", LogisticRegression(max_iter=max_iter, class_weight="balanced", random_state=0)),
    ])
    estimator.fit(_feature_frame(train), y)
    return FittedModel(estimator, NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def apply_calibrated_gate(df: pd.DataFrame, fitted: FittedModel) -> pd.DataFrame:
    out = add_derived_features(df)
    if fitted.estimator is None:
        out["lambda"] = float(fitted.fallback_value or 0.0)
    else:
        out["lambda"] = fitted.estimator.predict_proba(_feature_frame(out))[:, 1]
    out["lambda"] = pd.to_numeric(out["lambda"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["model_pred"] = out["base_rank_score"] + out["lambda"] * out["memory_rank_score"]
    out["model"] = "calibrated_gate"
    return add_scope_columns(out)


def fit_residual_calibrator(train_df: pd.DataFrame, *, alpha: float = 1.0, min_rows: int = 20) -> FittedModel:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred"])
    y = train["target"] - train["base_pred"]
    if len(train) < min_rows:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=0.0)
    estimator = Pipeline([
        ("prep", _preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", Ridge(alpha=float(alpha))),
    ])
    estimator.fit(_feature_frame(train), y)
    return FittedModel(estimator, NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def apply_residual_calibrator(df: pd.DataFrame, fitted: FittedModel, *, model_name: str = "residual_calib_linear") -> pd.DataFrame:
    out = add_derived_features(df)
    if fitted.estimator is None:
        out["calibrated_memory_residual"] = float(fitted.fallback_value or 0.0)
    else:
        out["calibrated_memory_residual"] = fitted.estimator.predict(_feature_frame(out))
    out["calibrated_memory_rank_score"] = out.groupby("datetime")["calibrated_memory_residual"].transform(daily_rank_score)
    out["model_pred"] = out["base_rank_score"] + out["calibrated_memory_rank_score"]
    out["model"] = model_name
    return add_scope_columns(out)


def fit_event_type_scalars(train_df: pd.DataFrame, *, min_rows: int = 10, clip_min: float = -1.0, clip_max: float = 1.0) -> dict[str, float]:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred", "memory_residual"])
    scalars: dict[str, float] = {}
    for event_type, g in train.groupby("event_type"):
        if len(g) < min_rows:
            continue
        x = g["memory_residual"].to_numpy(dtype=float)
        y = (g["target"] - g["base_pred"]).to_numpy(dtype=float)
        denom = float(np.dot(x, x))
        val = 0.0 if denom < 1e-12 else float(np.dot(x, y) / denom)
        scalars[str(event_type)] = float(np.clip(val, clip_min, clip_max))
    default = 0.0
    if scalars:
        default = float(np.median(list(scalars.values())))
    scalars["__default__"] = default
    return scalars


def apply_event_type_scalars(df: pd.DataFrame, scalars: dict[str, float]) -> pd.DataFrame:
    out = add_derived_features(df)
    out["event_type_lambda"] = out["event_type"].map(scalars).fillna(float(scalars.get("__default__", 0.0)))
    out["calibrated_memory_residual"] = out["event_type_lambda"] * out["memory_residual"]
    out["calibrated_memory_rank_score"] = out.groupby("datetime")["calibrated_memory_residual"].transform(daily_rank_score)
    out["model_pred"] = out["base_rank_score"] + out["calibrated_memory_rank_score"]
    out["model"] = "residual_calib_event_type_specific_scaling"
    return add_scope_columns(out)


def fit_trust_memory(train_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred", "memory_residual"]).copy()
    keys = list(cfg.get("keys", ["event_type", "impact_horizon", "impact_direction"]))
    for key in keys:
        if key not in train.columns:
            train[key] = "unknown"
    residual = train["target"] - train["base_pred"]
    if cfg.get("utility", "direction_correct") == "abs_error_improvement":
        train["trust_utility"] = ((train["target"] - train["base_pred"]).abs() - (train["target"] - train["model_pred"]).abs()).clip(-1.0, 1.0)
        global_prior = float(train["trust_utility"].mean()) if len(train) else 0.0
    else:
        train["trust_utility"] = (np.sign(train["memory_residual"]) == np.sign(residual)).astype(float)
        global_prior = float(train["trust_utility"].mean()) if len(train) else float(cfg.get("neutral_trust", 0.5))
    min_rows = int(cfg.get("min_rows_per_key", 20))
    shrinkage = float(cfg.get("shrinkage", 50.0))
    rows = []
    grouped = train.groupby(keys, dropna=False)
    for values, g in grouped:
        if not isinstance(values, tuple):
            values = (values,)
        raw = float(g["trust_utility"].mean())
        n = int(len(g))
        shrunk = (raw * n + global_prior * shrinkage) / (n + shrinkage)
        row = {key: val for key, val in zip(keys, values)}
        row.update({"n_trust_rows": n, "raw_trust_score": raw, "trust_score": shrunk if n >= min_rows else global_prior, "global_trust_prior": global_prior})
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame([{**{key: "__default__" for key in keys}, "n_trust_rows": 0, "raw_trust_score": global_prior, "trust_score": global_prior, "global_trust_prior": global_prior}])
    return out


def apply_trust_gate(df: pd.DataFrame, trust_table: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = add_derived_features(df)
    keys = list(cfg.get("keys", ["event_type", "impact_horizon", "impact_direction"]))
    for key in keys:
        if key not in out.columns:
            out[key] = "unknown"
    cols = keys + ["trust_score", "n_trust_rows", "raw_trust_score", "global_trust_prior"]
    merged = out.merge(trust_table[[c for c in cols if c in trust_table.columns]], on=keys, how="left")
    neutral = float(cfg.get("neutral_trust", 0.5))
    merged["trust_score"] = pd.to_numeric(merged["trust_score"], errors="coerce").fillna(neutral).clip(0.0, 1.0)
    retrieval_quality = (0.5 * merged["memory_confidence"].clip(0.0, 1.0) + 0.5 * np.tanh(merged["abs_residual_tstat"] / 3.0)).clip(0.0, 1.0)
    merged["lambda"] = (merged["trust_score"] * retrieval_quality).clip(0.0, 1.0)
    merged["model_pred"] = merged["base_rank_score"] + merged["lambda"] * merged["memory_rank_score"]
    merged["model"] = "trust_memory_gate"
    return add_scope_columns(merged)


def _utility_series(train: pd.DataFrame, utility: str) -> pd.Series:
    residual = train["target"] - train["base_pred"]
    if utility == "abs_error_improvement":
        return ((train["target"] - train["base_pred"]).abs() - (train["target"] - train["model_pred"]).abs()).clip(-1.0, 1.0)
    return (np.sign(train["memory_residual"]) == np.sign(residual)).astype(float)


def fit_hierarchical_trust(train_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred", "memory_residual"]).copy()
    levels = list(cfg.get("levels", [[], ["event_type"], ["event_type", "impact_horizon"], ["event_type", "impact_horizon", "impact_direction"]]))
    shrinkage = list(cfg.get("shrinkage", [300.0, 150.0, 75.0, 35.0]))
    utility = cfg.get("utility", "direction_correct")
    neutral = float(cfg.get("neutral_trust", 0.5))
    if train.empty:
        return {"levels": levels, "tables": {}, "global_prior": neutral, "shrinkage": shrinkage}
    train["trust_utility"] = _utility_series(train, utility)
    global_prior = float(train["trust_utility"].mean()) if len(train) else neutral
    tables: dict[str, pd.DataFrame] = {}
    prior = global_prior
    for i, keys in enumerate(levels):
        level_name = "global" if not keys else "__".join(keys)
        s = float(shrinkage[min(i, len(shrinkage) - 1)])
        if not keys:
            tables[level_name] = pd.DataFrame([{"level": level_name, "n_level_rows": len(train), "raw_level_trust": global_prior, "level_trust": global_prior}])
            prior = global_prior
            continue
        for key in keys:
            if key not in train.columns:
                train[key] = "unknown"
        rows = []
        for values, g in train.groupby(keys, dropna=False):
            if not isinstance(values, tuple):
                values = (values,)
            raw = float(g["trust_utility"].mean())
            n = int(len(g))
            level_trust = (raw * n + prior * s) / (n + s)
            row = {key: val for key, val in zip(keys, values)}
            row.update({"level": level_name, "n_level_rows": n, "raw_level_trust": raw, "level_trust": float(np.clip(level_trust, 0.0, 1.0))})
            rows.append(row)
        tables[level_name] = pd.DataFrame(rows)
    return {"levels": levels, "tables": tables, "global_prior": global_prior, "shrinkage": shrinkage}


def hierarchical_trust_table(model: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, table in model.get("tables", {}).items():
        t = table.copy()
        t.insert(0, "level_name", name)
        rows.append(t)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def apply_hierarchical_trust_score(df: pd.DataFrame, model: dict[str, Any]) -> pd.DataFrame:
    out = add_derived_features(df)
    out["hierarchical_trust_score"] = float(model.get("global_prior", 0.5))
    for keys in model.get("levels", []):
        if not keys:
            continue
        name = "__".join(keys)
        table = model.get("tables", {}).get(name)
        if table is None or table.empty:
            continue
        merge_cols = keys + ["level_trust", "n_level_rows"]
        tmp = out.merge(table[[c for c in merge_cols if c in table.columns]], on=keys, how="left")
        mask = tmp["level_trust"].notna()
        out.loc[mask.to_numpy(), "hierarchical_trust_score"] = tmp.loc[mask, "level_trust"].to_numpy()
        if f"{name}_n_level_rows" not in out.columns:
            out[f"{name}_n_level_rows"] = tmp.get("n_level_rows", pd.Series(np.nan, index=tmp.index)).to_numpy()
    out["hierarchical_trust_score"] = pd.to_numeric(out["hierarchical_trust_score"], errors="coerce").fillna(float(model.get("global_prior", 0.5))).clip(0.0, 1.0)
    return out


def fit_anti_harm_gate(train_df: pd.DataFrame, *, min_rows: int = 100, max_iter: int = 1000, neutral_harm_probability: float = 0.5) -> FittedModel:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred", "model_pred"])
    base_abs = (train["target"] - train["base_pred"]).abs()
    overlay_abs = (train["target"] - train["model_pred"]).abs()
    y = (overlay_abs > base_abs).astype(int)
    if len(train) < min_rows or y.nunique() < 2:
        fallback = float(y.mean()) if len(y) else float(neutral_harm_probability)
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=fallback)
    estimator = Pipeline([
        ("prep", _preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", LogisticRegression(max_iter=max_iter, class_weight="balanced", random_state=0)),
    ])
    estimator.fit(_feature_frame(train), y)
    return FittedModel(estimator, NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def apply_generalized_gate(df: pd.DataFrame, trust_model: dict[str, Any], anti_harm: FittedModel, cfg: dict[str, Any]) -> pd.DataFrame:
    out = apply_hierarchical_trust_score(df, trust_model)
    if anti_harm.estimator is None:
        out["harm_probability"] = float(anti_harm.fallback_value or cfg.get("neutral_harm_probability", 0.5))
    else:
        out["harm_probability"] = anti_harm.estimator.predict_proba(_feature_frame(out))[:, 1]
    out["harm_probability"] = pd.to_numeric(out["harm_probability"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    retrieval_quality = (0.5 * out["memory_confidence"].clip(0.0, 1.0) + 0.5 * np.tanh(out["abs_residual_tstat"] / 3.0)).clip(0.0, 1.0)
    out["retrieval_quality"] = retrieval_quality
    out["lambda"] = (out["hierarchical_trust_score"] * out["retrieval_quality"] * (1.0 - out["harm_probability"])).clip(float(cfg.get("min_lambda", 0.0)), float(cfg.get("max_lambda", 1.0)))
    out["model_pred"] = out["base_rank_score"] + out["lambda"] * out["memory_rank_score"]
    out["model"] = "generalized_trust_anti_harm_gate"
    return add_scope_columns(out)


def fit_lgbm_ranker(train_df: pd.DataFrame, cfg: dict[str, Any], *, min_rows: int = 100) -> FittedModel:
    try:
        from lightgbm import LGBMRanker
    except Exception:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=0.0)
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred"]).copy()
    train["residual_target"] = train["target"] - train["base_pred"]
    train = train.sort_values(["datetime", "instrument"])
    groups = train.groupby("datetime").size().to_numpy(dtype=int)
    valid_dates = groups >= 3
    if valid_dates.sum() == 0 or len(train) < min_rows:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=0.0)
    keep_dates = train.groupby("datetime").size().loc[lambda s: s >= 3].index
    train = train[train["datetime"].isin(keep_dates)].copy()
    groups = train.groupby("datetime").size().to_numpy(dtype=int)
    y_pct = train.groupby("datetime")["residual_target"].rank(method="average", pct=True)
    y = np.floor(y_pct.to_numpy(dtype=float) * 20.0).clip(0, 20).astype(int)
    estimator = Pipeline([
        ("prep", _preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", LGBMRanker(
            objective="lambdarank",
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.05)),
            num_leaves=int(cfg.get("num_leaves", 15)),
            min_child_samples=int(cfg.get("min_child_samples", 20)),
            random_state=int(cfg.get("seed", 0)),
            verbose=-1,
        )),
    ])
    estimator.named_steps["prep"].fit(_feature_frame(train))
    x = estimator.named_steps["prep"].transform(_feature_frame(train))
    estimator.named_steps["model"].fit(x, y, group=groups)
    return FittedModel(estimator, NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def apply_lgbm_ranker(df: pd.DataFrame, fitted: FittedModel) -> pd.DataFrame:
    out = add_derived_features(df)
    if fitted.estimator is None:
        out["ranker_event_score"] = float(fitted.fallback_value or 0.0)
    else:
        out["ranker_event_score"] = fitted.estimator.predict(_feature_frame(out))
    out["ranker_event_rank_score"] = out.groupby("datetime")["ranker_event_score"].transform(daily_rank_score)
    out["model_pred"] = out["base_rank_score"] + out["ranker_event_rank_score"]
    out["model"] = "residual_calib_lgbm_ranker"
    return add_scope_columns(out)


def purged_training_frame(df: pd.DataFrame, *, validation_end: str, test_start: str, purge_days: int, embargo_days: int) -> pd.DataFrame:
    cutoff = min(pd.Timestamp(validation_end), pd.Timestamp(test_start) - pd.offsets.BDay(int(purge_days) + int(embargo_days)))
    return df[df["datetime"] <= cutoff].copy()


def purge_embargo_audit(folds: list[dict[str, Any]], *, purge_days: int, embargo_days: int) -> pd.DataFrame:
    rows = []
    for fold in folds:
        raw_validation_end = pd.Timestamp(fold["validation_end"])
        test_start = pd.Timestamp(fold["test_start"])
        effective_train_end = min(raw_validation_end, test_start - pd.offsets.BDay(int(purge_days) + int(embargo_days)))
        ok = effective_train_end < test_start
        rows.append({
            "fold": fold.get("name", ""),
            "purge_days": int(purge_days),
            "embargo_days": int(embargo_days),
            "raw_validation_end": str(raw_validation_end.date()),
            "test_start": str(test_start.date()),
            "effective_train_end": str(effective_train_end.date()),
            "status": "pass" if ok else "fail",
        })
    return pd.DataFrame(rows)


def fit_lgbm_calibrator(train_df: pd.DataFrame, cfg: dict[str, Any], *, min_rows: int = 20) -> FittedModel:
    try:
        from lightgbm import LGBMRegressor
    except Exception:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=0.0)
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred"])
    if len(train) < min_rows:
        return FittedModel(None, NUMERIC_FEATURES, CATEGORICAL_FEATURES, fallback_value=0.0)
    y = train["target"] - train["base_pred"]
    estimator = Pipeline([
        ("prep", _preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", LGBMRegressor(
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.05)),
            num_leaves=int(cfg.get("num_leaves", 15)),
            min_child_samples=int(cfg.get("min_child_samples", 20)),
            random_state=int(cfg.get("seed", 0)),
            verbose=-1,
        )),
    ])
    estimator.fit(_feature_frame(train), y)
    return FittedModel(estimator, NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def shock_thresholds(train_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    train = add_derived_features(train_df).dropna(subset=["target", "base_pred"])
    abs_q = float(cfg.get("abs_return_quantile", 0.90))
    resid_q = float(cfg.get("residual_quantile", 0.90))
    return {
        "abnormal_abs_return_threshold": float(train["target"].abs().quantile(abs_q)) if not train.empty else float("inf"),
        "abnormal_residual_threshold": float((train["target"] - train["base_pred"]).abs().quantile(resid_q)) if not train.empty else float("inf"),
    }


def add_shock_labels(df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    out = add_derived_features(df)
    out["abnormal_abs_return"] = out["target"].abs() >= float(thresholds["abnormal_abs_return_threshold"])
    out["abnormal_residual"] = (out["target"] - out["base_pred"]).abs() >= float(thresholds["abnormal_residual_threshold"])
    out["abnormal_volume"] = False
    out["abnormal_volume_available"] = False
    return out


def _safe_auc(y: pd.Series, score: pd.Series, metric: str) -> float:
    yv = y.astype(int)
    sv = pd.to_numeric(score, errors="coerce")
    ok = sv.notna() & yv.notna()
    yv = yv[ok]
    sv = sv[ok]
    if len(yv) == 0 or yv.nunique() < 2:
        return float("nan")
    try:
        if metric == "roc_auc":
            return float(roc_auc_score(yv, sv))
        return float(average_precision_score(yv, sv))
    except ValueError:
        return float("nan")


def _topk_stats(y: pd.Series, score: pd.Series, frac: float) -> dict[str, float]:
    work = pd.DataFrame({"y": y.astype(int), "score": pd.to_numeric(score, errors="coerce")}).dropna()
    if work.empty:
        return {"precision": float("nan"), "recall": float("nan"), "hit_rate": float("nan")}
    k = max(1, int(np.ceil(len(work) * frac)))
    pred = pd.Series(False, index=work.index)
    pred.loc[work["score"].nlargest(k).index] = True
    return {
        "precision": float(precision_score(work["y"], pred, zero_division=0)),
        "recall": float(recall_score(work["y"], pred, zero_division=0)),
        "hit_rate": float(work.loc[pred, "y"].mean()) if pred.any() else float("nan"),
    }


def _daily_topk_precision(df: pd.DataFrame, label_col: str, score_col: str, frac: float) -> float:
    vals = []
    for _, g in df.groupby("datetime"):
        work = g[[label_col, score_col]].dropna()
        if work.empty:
            continue
        k = max(1, int(np.ceil(len(work) * frac)))
        vals.append(float(work.loc[work[score_col].nlargest(k).index, label_col].astype(int).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def abnormal_shock_eval(df: pd.DataFrame, *, score_cols: dict[str, str], label_cols: Iterable[str], scopes: Iterable[str], top_fracs: Iterable[float]) -> pd.DataFrame:
    rows = []
    scoped = add_scope_columns(df)
    for label_col in label_cols:
        for score_name, score_col in score_cols.items():
            if score_col not in scoped.columns:
                continue
            for scope in scopes:
                work = scoped[scoped[scope].eq(True)].copy() if scope in scoped.columns else scoped.iloc[0:0].copy()
                row = {
                    "label": label_col,
                    "score_name": score_name,
                    "scope": scope,
                    "n_rows": int(len(work)),
                    "positive_rate": float(work[label_col].mean()) if len(work) else float("nan"),
                    "auroc": _safe_auc(work[label_col], work[score_col], "roc_auc") if len(work) else float("nan"),
                    "auprc": _safe_auc(work[label_col], work[score_col], "auprc") if len(work) else float("nan"),
                }
                for frac in top_fracs:
                    stats = _topk_stats(work[label_col], work[score_col], float(frac)) if len(work) else {"precision": float("nan"), "recall": float("nan"), "hit_rate": float("nan")}
                    suffix = str(int(round(float(frac) * 100)))
                    row[f"precision_at_{suffix}pct"] = stats["precision"]
                    row[f"recall_at_{suffix}pct"] = stats["recall"]
                    row[f"hitrate_at_{suffix}pct"] = stats["hit_rate"]
                    row[f"daily_top_{suffix}pct_precision"] = _daily_topk_precision(work, label_col, score_col, float(frac)) if len(work) else float("nan")
                rows.append(row)
    return pd.DataFrame(rows)


def _portfolio_daily(df: pd.DataFrame, score_col: str, *, n_groups: int, min_rows: int, cost_bps: float) -> pd.DataFrame:
    rows = []
    for dt, g in df.groupby("datetime"):
        g = g.dropna(subset=["target", score_col]).copy()
        if len(g) < min_rows:
            continue
        groups = max(2, min(int(n_groups), len(g) // 2))
        if groups < 2 or g[score_col].nunique() < 2:
            continue
        ranks = g[score_col].rank(method="first")
        g["bucket"] = pd.qcut(ranks, groups, labels=False, duplicates="drop")
        if g["bucket"].nunique() < 2:
            continue
        top = g[g["bucket"].eq(g["bucket"].max())]
        bot = g[g["bucket"].eq(g["bucket"].min())]
        gross = float(top["target"].mean() - bot["target"].mean())
        cost = 2.0 * float(cost_bps) / 1e4
        rows.append({"datetime": dt, "gross": gross, "net": gross - cost, "turnover": 2.0, "n_traded": int(len(top) + len(bot))})
    return pd.DataFrame(rows)


def event_portfolio_eval(frames: dict[str, pd.DataFrame], *, score_cols: dict[str, str], costs_bps: Iterable[float], n_groups: int, min_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    daily_rows = []
    scopes = {
        "activated_event_portfolio": "scope_activated",
        "reliable_event_portfolio": "scope_reliable_event",
        "event_vs_matched_control": "scope_event",
    }
    for model, frame in frames.items():
        scoped = add_scope_columns(add_derived_features(frame))
        for score_name, score_col in score_cols.items():
            if score_col not in scoped.columns:
                continue
            for scope_name, scope_col in scopes.items():
                work = scoped[scoped[scope_col].eq(True)].copy()
                for cost in costs_bps:
                    daily = _portfolio_daily(work, score_col, n_groups=n_groups, min_rows=min_rows, cost_bps=float(cost))
                    if not daily.empty:
                        daily["model"] = model
                        daily["score_name"] = score_name
                        daily["portfolio"] = scope_name
                        daily["cost_bps"] = float(cost)
                        daily_rows.append(daily)
                    net = daily["net"] if not daily.empty else pd.Series(dtype=float)
                    gross = daily["gross"] if not daily.empty else pd.Series(dtype=float)
                    breakeven = float(gross.mean() * 1e4 / 2.0) if len(gross) else float("nan")
                    summary_rows.append({
                        "model": model,
                        "score_name": score_name,
                        "portfolio": scope_name,
                        "cost_bps": float(cost),
                        "n_days": int(len(daily)),
                        "n_rows": int(len(work)),
                        "gross_return": cumulative_return(gross),
                        "net_return": cumulative_return(net),
                        "sharpe": sharpe_ratio(net),
                        "max_drawdown": max_drawdown(net),
                        "hit_rate": float((net > 0).mean()) if len(net) else float("nan"),
                        "turnover": float(daily["turnover"].mean()) if not daily.empty else float("nan"),
                        "break_even_cost_bps": breakeven,
                        "traded_stocks_per_day": float(daily["n_traded"].mean()) if not daily.empty else float("nan"),
                    })
    daily_out = pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()
    return pd.DataFrame(summary_rows), daily_out


def validate_walk_forward_folds(folds: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for fold in folds:
        train_end = pd.Timestamp(fold["train_end"])
        val_start = pd.Timestamp(fold["validation_start"])
        val_end = pd.Timestamp(fold["validation_end"])
        test_start = pd.Timestamp(fold["test_start"])
        test_end = pd.Timestamp(fold["test_end"])
        ok = train_end < val_start <= val_end < test_start <= test_end
        rows.append({"fold": fold.get("name", ""), "status": "pass" if ok else "fail", "train_end": str(train_end.date()), "validation_start": str(val_start.date()), "validation_end": str(val_end.date()), "test_start": str(test_start.date()), "test_end": str(test_end.date())})
    return pd.DataFrame(rows)


def no_test_tuning_audit(train_df: pd.DataFrame, test_df: pd.DataFrame, *, train_end: str, test_start: str) -> pd.DataFrame:
    cutoff = pd.Timestamp(train_end)
    start = pd.Timestamp(test_start)
    train_bad = train_df[train_df["datetime"] > cutoff]
    overlap = pd.merge(train_df[["datetime", "instrument"]], test_df[["datetime", "instrument"]], on=["datetime", "instrument"], how="inner")
    return pd.DataFrame([
        {"check_name": "training_rows_end_before_cutoff", "status": "pass" if train_bad.empty else "fail", "n_checked": len(train_df), "n_failed": len(train_bad), "note": f"requires training datetime <= {cutoff.date()}"},
        {"check_name": "test_rows_start_after_training", "status": "pass" if (test_df.empty or test_df["datetime"].min() >= start) else "fail", "n_checked": len(test_df), "n_failed": int((test_df["datetime"] < start).sum()) if not test_df.empty else 0, "note": f"requires test datetime >= {start.date()}"},
        {"check_name": "train_test_key_overlap", "status": "pass" if overlap.empty else "fail", "n_checked": len(train_df) + len(test_df), "n_failed": len(overlap), "note": "training/calibration keys must not overlap test keys"},
    ])


def reliability_calibration_bins(df: pd.DataFrame, *, score_col: str = "lambda", n_bins: int = 10) -> pd.DataFrame:
    work = add_scope_columns(add_derived_features(df)).copy()
    if score_col not in work.columns:
        return pd.DataFrame()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    work["utility_positive"] = ((work["target"] - work["model_pred"]).abs() < (work["target"] - work["base_pred"]).abs()).astype(int)
    work["residual_direction_correct"] = (np.sign(work["memory_residual"]) == np.sign(work["target"] - work["base_pred"])).astype(int)
    work["event_utility"] = (work["target"] - work["base_pred"]).abs() - (work["target"] - work["model_pred"]).abs()
    if "abnormal_residual" not in work.columns:
        work["abnormal_residual"] = False
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    work["reliability_bin"] = pd.cut(work[score_col], bins=bins, include_lowest=True, labels=False)
    rows = []
    for bin_id, g in work.groupby("reliability_bin", dropna=False):
        if pd.isna(bin_id):
            continue
        rankic = daily_rankic_delta(g, min_rows=3)
        rows.append({
            "bin_id": int(bin_id),
            "score_low": float(bins[int(bin_id)]),
            "score_high": float(bins[int(bin_id) + 1]),
            "n_rows": int(len(g)),
            "activation_rate": float(g["scope_activated"].mean()) if len(g) else float("nan"),
            "avg_lambda": float(g[score_col].mean()) if len(g) else float("nan"),
            "avg_event_confidence": float(g["event_confidence"].mean()) if len(g) else float("nan"),
            "avg_abs_tmem": float(g["abs_residual_tstat"].mean()) if len(g) else float("nan"),
            "actual_delta_rankic": float(rankic["delta_rankic"].mean()) if not rankic.empty else float("nan"),
            "residual_direction_accuracy": float(g["residual_direction_correct"].mean()) if len(g) else float("nan"),
            "abnormal_shock_rate": float(g["abnormal_residual"].mean()) if len(g) else float("nan"),
            "average_event_utility": float(g["event_utility"].mean()) if len(g) else float("nan"),
        })
    return pd.DataFrame(rows)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]


def report_markdown(sections: list[tuple[str, str | pd.DataFrame]], path: str | Path) -> None:
    parts = []
    for title, body in sections:
        parts.append(f"## {title}\n")
        if isinstance(body, pd.DataFrame):
            parts.append((body.to_markdown(index=False) if not body.empty else "_No rows._") + "\n")
        else:
            parts.append(str(body).rstrip() + "\n")
    path = Path(path)
    ensure_dir(path)
    path.write_text("\n".join(parts), encoding="utf-8")
