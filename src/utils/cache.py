"""
JSONL-based deterministic cache for LLM outputs (spec §2.3 #4 & §6.1.2 #6).

Keying strategy:
    key = sha256(prompt_text || "::" || model || "::" || temperature)

The cache file is append-only on writes and fully scanned on first read into an
in-memory dict. JSONL is preferred over SQLite for cross-platform diffability.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Optional


class JsonlCache:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._lock = threading.Lock()

    @staticmethod
    def make_key(prompt: str, model: str, temperature: float) -> str:
        h = hashlib.sha256()
        h.update(prompt.encode("utf-8"))
        h.update(f"::{model}::{temperature:.4f}".encode("utf-8"))
        return h.hexdigest()

    def _load(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = rec.get("key")
                    if k:
                        self._index[k] = rec
        self._loaded = True

    def get(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            self._load()
            return self._index.get(key)

    def put(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._load()
            rec = {"key": key, **payload}
            self._index[key] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        with self._lock:
            self._load()
            return len(self._index)
