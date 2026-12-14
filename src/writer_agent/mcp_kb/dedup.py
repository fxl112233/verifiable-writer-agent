"""Session-level invocation deduplication cache & loop breaker for read-only MCP tools.

Prevents an LLM agent from burning tokens and downstream search quota by repeatedly calling
the exact same tool with identical canonicalized arguments within a task/session.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from typing import Any


class ToolLoopGuardError(RuntimeError):
    """Raised when an agent exceeds the allowed repeat count for an identical tool call."""


def canonical_tool_key(
    *,
    tenant_id: str,
    brand_code: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 signature for `(scope, tool_name, canonical_args)`."""
    normalized = json.dumps(
        {
            "tenant_id": tenant_id,
            "brand_code": brand_code,
            "tool": tool_name,
            "args": arguments or {},
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class ToolCallDedupCache:
    """Thread-safe per-task cache for read-only MCP tool invocations with loop protection."""

    def __init__(self, *, max_identical_calls: int = 4) -> None:
        self.max_identical_calls = max(1, int(max_identical_calls))
        self._lock = threading.RLock()
        self._cache: dict[str, Any] = {}
        self._counts: dict[str, int] = {}
        self._hits = 0
        self._misses = 0
        self._loop_blocks = 0

    def lookup(self, key: str) -> tuple[bool, Any]:
        """Return `(found, deep_copied_value)` and enforce loop guard on excessive repeats."""
        with self._lock:
            if key not in self._cache:
                return False, None
            count = self._counts.get(key, 1) + 1
            self._counts[key] = count
            if count > self.max_identical_calls:
                self._loop_blocks += 1
                raise ToolLoopGuardError(
                    f"Tool loop guard triggered: identical call repeated {count} times "
                    f"(limit={self.max_identical_calls}). Reuse existing evidence instead of retrying."
                )
            self._hits += 1
            return True, copy.deepcopy(self._cache[key])

    def store(self, key: str, value: Any) -> None:
        with self._lock:
            self._cache[key] = copy.deepcopy(value)
            self._counts[key] = 1
            self._misses += 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "unique_calls": len(self._cache),
                "cache_hits": self._hits,
                "cache_misses": self._misses,
                "loop_blocks": self._loop_blocks,
            }
