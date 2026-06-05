"""LLM event-structuring submodule (spec §6.1 + §16.2 V2: event embedding)."""
from .event_schema import (
    EVENT_TYPES,
    IMPACT_DIRECTIONS,
    IMPACT_HORIZONS,
    StructuredEvent,
)
from .llm_client import LLMClient, LLMResponse
from .event_structurer import EventStructurer
from .event_embedder import EmbedderConfig, EventEmbedder

__all__ = [
    "EVENT_TYPES",
    "IMPACT_DIRECTIONS",
    "IMPACT_HORIZONS",
    "StructuredEvent",
    "LLMClient",
    "LLMResponse",
    "EventStructurer",
    "EmbedderConfig",
    "EventEmbedder",
]
