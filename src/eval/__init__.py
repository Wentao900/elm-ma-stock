"""Evaluation metrics (spec §7)."""
from .prediction_metrics  import (
    prediction_metrics, ic_score, rank_ic_score,
    act_style_metrics, cross_sectional_ic_score, icir_from_series,
)
from .classification_metrics import classification_metrics
from .trading_metrics import (
    realised_strategy_returns,
    trading_metrics,
    cumulative_return,
    annualised_return,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
)
from .agent_metrics import (
    agent_process_metrics,
    event_precision_at_k,
    retrieval_hit_at_k,
    lag_accuracy,
    coordination_gain,
)
from .conflict_metrics import conflict_metrics
from .cost_metrics import cost_metrics
from .llm_quality import llm_structuring_quality, per_class_report
from .latency_metrics import latency_report
from .sector_metrics import (
    attach_sector,
    per_sector_backtest_metrics,
    per_sector_prediction_metrics,
    sector_exposure_summary,
)
from .portfolio_backtest import (
    PortfolioConfig, portfolio_backtest, portfolio_metrics,
)

__all__ = [
    "prediction_metrics", "ic_score", "rank_ic_score",
    "act_style_metrics", "cross_sectional_ic_score", "icir_from_series",
    "classification_metrics",
    "realised_strategy_returns", "trading_metrics",
    "cumulative_return", "annualised_return", "sharpe_ratio", "sortino_ratio",
    "max_drawdown",
    "agent_process_metrics", "event_precision_at_k", "retrieval_hit_at_k",
    "lag_accuracy", "coordination_gain",
    "conflict_metrics", "cost_metrics",
    "llm_structuring_quality", "per_class_report",
    "latency_report",
    "attach_sector", "per_sector_backtest_metrics", "per_sector_prediction_metrics",
    "sector_exposure_summary",
    "PortfolioConfig", "portfolio_backtest", "portfolio_metrics",
]
