"""Event-Lag-Memory bank (spec §6.2.4 + §16.2 V2 embedding upgrade)."""
from .build_memory_bank import build_memory_bank
from .retrieve_cases import (
    retrieve_similar_cases,
    retrieve_counterfactual_cases,
    MemoryRetrievalResult,
    CounterfactualRetrievalResult,
    MemoryScoringConfig,
)
from .update_memory import append_to_memory
from .embedding_index import EmbeddingIndex, EmbeddingIndexHit
from .counterfactual_memory import (
    CounterfactualCaseViews,
    build_counterfactual_case_artifacts,
    build_counterfactual_case_prototype_features,
    build_counterfactual_case_token_frame,
    default_counterfactual_feature_columns,
    retrieve_counterfactual_case_views,
    train_panel_learned_retriever,
)

__all__ = [
    "build_memory_bank",
    "retrieve_similar_cases",
    "retrieve_counterfactual_cases",
    "MemoryRetrievalResult",
    "CounterfactualRetrievalResult",
    "MemoryScoringConfig",
    "append_to_memory",
    "EmbeddingIndex",
    "EmbeddingIndexHit",
    "CounterfactualCaseViews",
    "default_counterfactual_feature_columns",
    "retrieve_counterfactual_case_views",
    "build_counterfactual_case_artifacts",
    "build_counterfactual_case_prototype_features",
    "build_counterfactual_case_token_frame",
    "train_panel_learned_retriever",
]
