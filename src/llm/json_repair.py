"""
Module: src/llm/json_repair.py

Best-effort recovery of JSON from sloppy LLM outputs. Handles three common
failure modes:
  1. JSON wrapped in ```json ... ``` fences.
  2. Trailing text after the JSON object.
  3. Unescaped trailing commas before } or ].

This is intentionally conservative: if repair fails we return None and let the
caller log an error and fall back.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _strip_fences(text: str) -> str:
    m = _FENCE.search(text)
    return m.group(1) if m else text


def _slice_outer_object(text: str) -> Optional[str]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def repair_json(text: str) -> Optional[Any]:
    if not text:
        return None
    cleaned = _strip_fences(text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    inner = _slice_outer_object(cleaned)
    if inner is None:
        return None
    inner = _TRAILING_COMMA.sub(r"\1", inner)
    try:
        return json.loads(inner)
    except json.JSONDecodeError:
        return None
