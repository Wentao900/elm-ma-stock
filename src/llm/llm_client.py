"""
Module: src/llm/llm_client.py

Reference:
- Repository: openai/openai-python (Apache-2.0)
- URL: https://github.com/openai/openai-python
- Usage: import the public `OpenAI` class; no source code copied.

Adaptation:
1. Reads `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` from env (also accepts
   .env via python-dotenv).
2. JSONL cache via `JsonlCache` to guarantee deterministic re-runs (spec §2.3 #4).
3. Rule-based fallback when no API key is present, so the entire pipeline still
   produces an `event_table_llm.parquet` for offline development.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from ..utils.cache import JsonlCache
from ..utils.logger import get_logger
from ..utils.timing import REGISTRY as _LATENCY

logger = get_logger("elm_ma.llm")


@dataclass
class LLMResponse:
    text: str
    cached: bool
    model: str
    usage: dict | None = None
    elapsed_ms: float = 0.0       # V3: wall-clock latency of THIS call (0 for cache hit)


class LLMClient:
    """Thin OpenAI-compatible client with JSONL caching and offline fallback."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        request_timeout: int = 60,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
        cache_path: Optional[str] = None,
        response_format: Optional[str] = "json_object",
        max_inflight: Optional[int] = None,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "qwen-plus")
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.request_timeout = int(request_timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.response_format = response_format
        self.cache: Optional[JsonlCache] = JsonlCache(cache_path) if cache_path else None
        self._client = None
        self._inflight = threading.Semaphore(max(1, int(max_inflight))) if max_inflight else None

    @property
    def is_offline(self) -> bool:
        return not self.api_key or self.api_key.startswith("sk-replace-me")

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.is_offline:
            return None
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai>=1.30 is required") from exc
        kwargs = {"api_key": self.api_key, "timeout": self.request_timeout}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def chat(self, messages: List[dict[str, str]]) -> LLMResponse:
        prompt_blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        cache_key = JsonlCache.make_key(prompt_blob, self.model, self.temperature)

        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None and "text" in cached:
                _LATENCY.add("llm_cache_hit", 0.0, {"model": self.model})
                return LLMResponse(
                    text=cached["text"], cached=True,
                    model=cached.get("model", self.model),
                    usage=cached.get("usage"),
                    elapsed_ms=0.0,
                )

        if self.is_offline:
            raise RuntimeError(
                "LLM_API_KEY is not set; cannot make a live call. "
                "Use EventStructurer with allow_rule_fallback=True for offline runs."
            )

        client = self._get_client()
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                kwargs = dict(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                if self.response_format == "json_object":
                    kwargs["response_format"] = {"type": "json_object"}
                t0 = time.perf_counter()
                if self._inflight is not None:
                    with self._inflight:
                        resp = client.chat.completions.create(**kwargs)
                else:
                    resp = client.chat.completions.create(**kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                text = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else None
                out = LLMResponse(text=text, cached=False, model=self.model,
                                  usage=usage_dict, elapsed_ms=elapsed_ms)
                if self.cache is not None:
                    self.cache.put(cache_key, {
                        "text": text,
                        "model": self.model,
                        "usage": usage_dict,
                        "elapsed_ms": elapsed_ms,
                    })
                _LATENCY.add("llm_call", elapsed_ms, {
                    "model": self.model,
                    "prompt_tokens": (usage_dict or {}).get("prompt_tokens"),
                    "completion_tokens": (usage_dict or {}).get("completion_tokens"),
                })
                return out
            except Exception as exc:  # broad on purpose: transient network errors
                last_err = exc
                wait = self.retry_backoff ** (attempt - 1)
                logger.warning("LLM call failed (attempt %d/%d): %s — retrying in %.1fs",
                               attempt, self.max_retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} retries: {last_err}")
