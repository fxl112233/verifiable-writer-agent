"""Structured JSON Trace/Span Logging & Production Observability Metrics.

Provides:
1. W3C/OpenTelemetry-compatible `trace_id` / `span_id` / `parent_span_id` hierarchy for
   every LangGraph run and node execution.
2. Structured JSONL event logging (`StructuredTraceLogger`) without external APM lock-in.
3. Aggregation of P50/P95/P99 node latencies, task success/failure/recovery rates,
   termination-reason breakdown, prompt prefix cache hit rate, and Prometheus text export.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable, Sequence

_JSON_LOGGER = logging.getLogger("writer_agent.trace")
if not _JSON_LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _JSON_LOGGER.addHandler(_handler)
    _JSON_LOGGER.propagate = False
_JSON_LOGGER.setLevel(logging.INFO)


def new_trace_id() -> str:
    """Return a 32-hex W3C Trace-Context compatible trace identifier."""
    return uuid.uuid4().hex


def new_span_id() -> str:
    """Return a 16-hex OpenTelemetry-compatible span identifier."""
    return uuid.uuid4().hex[:16]


def emit_structured_log(
    event: str,
    *,
    trace_id: str = "",
    span_id: str = "",
    parent_span_id: str = "",
    task_id: str = "",
    tenant_id: str = "",
    brand_code: str = "",
    node_name: str = "",
    status: str = "",
    latency_ms: float | None = None,
    extra: dict[str, Any] | None = None,
    level: int = logging.INFO,
) -> dict[str, Any]:
    """Emit one structured JSON log record and return the serialized dict for testing/capture."""
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_span_id,
        "task_id": task_id,
        "tenant_id": tenant_id,
        "brand_code": brand_code,
        "node_name": node_name,
        "status": status,
    }
    if latency_ms is not None:
        record["latency_ms"] = round(float(latency_ms), 2)
    if extra:
        record.update(extra)
    _JSON_LOGGER.log(level, json.dumps(record, ensure_ascii=False, default=str))
    return record


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g. P50, P95, P99) in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 2)
    weight = rank - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 2)


def build_trace_tree(traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build a structured, waterfall-ready Trace/Span tree from persisted `agent_traces` rows."""
    if not traces:
        return {"trace_id": "", "span_count": 0, "total_latency_ms": 0.0, "error_spans": 0, "spans": []}

    trace_id = next((str(t.get("trace_id") or "") for t in traces if t.get("trace_id")), "")
    spans: list[dict[str, Any]] = []
    offset_ms = 0.0
    error_spans = 0

    for row in traces:
        dur = round(float(row.get("latency_ms", 0.0) or 0.0), 2)
        status = str(row.get("status", ""))
        if status == "failed":
            error_spans += 1
        spans.append(
            {
                "id": row.get("id"),
                "trace_id": row.get("trace_id") or trace_id,
                "span_id": row.get("span_id") or "",
                "parent_span_id": row.get("parent_span_id") or "",
                "node_name": row.get("node_name", ""),
                "agent_role": row.get("agent_role", ""),
                "status": status,
                "start_offset_ms": round(offset_ms, 2),
                "duration_ms": dur,
                "route_decision": row.get("route_decision") or "",
                "error_type": row.get("error_type") or "",
                "error_message": row.get("error_message") or "",
                "created_at": row.get("created_at") or "",
            }
        )
        offset_ms += dur

    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "total_latency_ms": round(offset_ms, 2),
        "error_spans": error_spans,
        "spans": spans,
    }


def compute_observability_summary(
    *,
    tasks: Iterable[dict[str, Any]],
    traces: Iterable[dict[str, Any]],
    usage_records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate global Agent Runtime SLIs: reliability, recovery, latency percentiles, cache & cost."""
    task_list = list(tasks)
    trace_list = list(traces)
    usage_list = list(usage_records)

    status_counts: dict[str, int] = {}
    termination_counts: dict[str, int] = {}
    rolled_back_count = 0
    recovered_tasks: set[str] = set()

    for t in task_list:
        st = str(t.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        raw_rev = t.get("review_json")
        if raw_rev:
            try:
                rev = json.loads(raw_rev) if isinstance(raw_rev, str) else raw_rev
            except ValueError:
                rev = {}
            if isinstance(rev, dict):
                reason = str(rev.get("termination_reason") or "")
                if reason:
                    termination_counts[reason] = termination_counts.get(reason, 0) + 1
                if rev.get("rolled_back_to_best"):
                    rolled_back_count += 1

    node_latencies: dict[str, list[float]] = {}
    node_errors: dict[str, int] = {}
    total_spans = 0
    failed_spans = 0

    for sp in trace_list:
        total_spans += 1
        node = str(sp.get("node_name", "unknown"))
        st = str(sp.get("status", ""))
        lat = float(sp.get("latency_ms", 0.0) or 0.0)
        node_latencies.setdefault(node, []).append(lat)
        if st == "failed":
            failed_spans += 1
            node_errors[node] = node_errors.get(node, 0) + 1
        if sp.get("route_decision") == "checkpoint_recovered":
            recovered_tasks.add(str(sp.get("task_id", "")))

    latency_by_node: dict[str, dict[str, Any]] = {}
    for node, lats in sorted(node_latencies.items()):
        latency_by_node[node] = {
            "count": len(lats),
            "errors": node_errors.get(node, 0),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "p99_ms": percentile(lats, 99),
        }

    total_prompt = 0
    total_cache = 0
    total_completion = 0
    total_cost = Decimal("0")
    for u in usage_list:
        total_prompt += int(u.get("prompt_tokens", 0) or 0)
        total_cache += int(u.get("cache_read_tokens", 0) or 0)
        total_completion += int(u.get("completion_tokens", 0) or 0)
        total_cost += Decimal(str(u.get("cost_cny", "0") or "0"))

    cache_hit_rate = round((100.0 * total_cache / total_prompt), 2) if total_prompt > 0 else 0.0
    total_tasks = len(task_list)
    completed = status_counts.get("completed", 0)
    failed = status_counts.get("failed", 0)
    success_rate = round((100.0 * completed / total_tasks), 2) if total_tasks > 0 else 0.0

    return {
        "tasks": {
            "total": total_tasks,
            "by_status": status_counts,
            "success_rate_pct": success_rate,
            "failed_count": failed,
            "recovered_from_checkpoint_count": len(recovered_tasks),
            "rolled_back_to_best_count": rolled_back_count,
            "by_termination_reason": termination_counts,
        },
        "spans": {
            "total": total_spans,
            "failed": failed_spans,
            "error_rate_pct": round((100.0 * failed_spans / total_spans), 2) if total_spans > 0 else 0.0,
            "latency_by_node": latency_by_node,
        },
        "tokens_and_cost": {
            "prompt_tokens": total_prompt,
            "cache_read_tokens": total_cache,
            "completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "prefix_cache_hit_rate_pct": cache_hit_rate,
            "total_cost_cny": float(total_cost.quantize(Decimal("0.000001"))),
        },
    }


def render_prometheus_metrics(summary: dict[str, Any]) -> str:
    """Render observability summary in standard Prometheus text exposition format."""
    t = summary["tasks"]
    s = summary["spans"]
    c = summary["tokens_and_cost"]
    lines = [
        "# HELP writer_agent_tasks_total Total tasks processed by status.",
        "# TYPE writer_agent_tasks_total counter",
    ]
    for status, count in sorted(t["by_status"].items()):
        lines.append(f'writer_agent_tasks_total{{status="{status}"}} {count}')
    lines.extend(
        [
            "# HELP writer_agent_checkpoint_recoveries_total Total tasks recovered from persisted checkpoints.",
            "# TYPE writer_agent_checkpoint_recoveries_total counter",
            f"writer_agent_checkpoint_recoveries_total {t['recovered_from_checkpoint_count']}",
            "# HELP writer_agent_best_draft_rollbacks_total Total circuit-breaker rollbacks to best draft.",
            "# TYPE writer_agent_best_draft_rollbacks_total counter",
            f"writer_agent_best_draft_rollbacks_total {t['rolled_back_to_best_count']}",
            "# HELP writer_agent_spans_failed_total Total failed node execution spans.",
            "# TYPE writer_agent_spans_failed_total counter",
            f"writer_agent_spans_failed_total {s['failed']}",
            "# HELP writer_agent_prefix_cache_hit_rate_pct Aggregate prompt prefix cache hit rate (%).",
            "# TYPE writer_agent_prefix_cache_hit_rate_pct gauge",
            f"writer_agent_prefix_cache_hit_rate_pct {c['prefix_cache_hit_rate_pct']}",
            "# HELP writer_agent_cost_cny_total Cumulative LLM cost in CNY.",
            "# TYPE writer_agent_cost_cny_total counter",
            f"writer_agent_cost_cny_total {c['total_cost_cny']}",
            "# HELP writer_agent_node_latency_p95_ms P95 node latency in milliseconds.",
            "# TYPE writer_agent_node_latency_p95_ms gauge",
        ]
    )
    for node, stats in sorted(s["latency_by_node"].items()):
        lines.append(f'writer_agent_node_latency_p95_ms{{node="{node}"}} {stats["p95_ms"]}')
    return "\n".join(lines) + "\n"
