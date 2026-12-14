"""Tests for Crash Checkpoint Recovery, Distributed Trace/Span Logging, Observability & Eval Gate."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from writer_agent.config import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import evaluate_regression_gate, execute_benchmark
from writer_agent.agents.v2_langgraph import run_v2_start
from writer_agent.api.app import create_app
from writer_agent.db import AppDatabase
from writer_agent.llm import LLMGateway
from writer_agent.memory.service import SemanticMemoryService


class _CrashOnceOnWriterLLM(LLMGateway):
    """Simulates a transient crash inside `writer` on first execution, then succeeds on recovery."""

    def __init__(self) -> None:
        self.planner_calls = 0
        self.writer_calls = 0

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        ctx = mock_context or {}
        kind = ctx.get("kind")
        if kind == "planner":
            self.planner_calls += 1
        if kind == "writer":
            self.writer_calls += 1
            if self.writer_calls == 1:
                raise RuntimeError("Simulated upstream LLM 504 crash during writer")
        return await super().complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            mock_context=mock_context,
        )


@pytest.mark.asyncio
async def test_crash_checkpoint_recovery_trace_tree_and_observability_endpoints(tmp_path: Path):
    db = AppDatabase(tmp_path / "rec.db")
    cp = tmp_path / "rec_cp.db"
    llm = _CrashOnceOnWriterLLM()
    mem = SemanticMemoryService(db=db, llm=llm)

    task = db.create_task(tenant_id="t_obs", brand_code="nebula_cloud", title="Crash recovery test")
    db.add_message(task_id=task["id"], role="user", content="写一篇星云智算合规与算力指南")

    # 1. Initial run crashes mid-graph inside `writer` after planner & parallel research succeeded
    with pytest.raises(RuntimeError, match="Simulated upstream LLM 504 crash"):
        await run_v2_start(
            task_id=task["id"],
            tenant_id="t_obs",
            brand_code="nebula_cloud",
            user_request="写一篇星云智算合规与算力指南",
            require_human_approval=False,
            db=db,
            llm=llm,
            memory_service=mem,
            checkpoint_db_path=cp,
        )
    db.update_task(task["id"], status="failed", error_message="Simulated upstream LLM 504 crash during writer")

    assert llm.planner_calls == 1
    assert llm.writer_calls == 1

    # Verify failed span captured trace_id, span_id, error_type, error_message
    failed_traces = db.list_traces(task["id"])
    writer_fail = next(t for t in failed_traces if t["node_name"] == "writer" and t["status"] == "failed")
    assert len(writer_fail["trace_id"]) == 32
    assert len(writer_fail["span_id"]) == 16
    assert writer_fail["error_type"] == "RuntimeError"
    assert "504 crash" in writer_fail["error_message"]

    # 2. Recover via FastAPI POST /api/tasks/{task_id}/recover directly from persisted checkpoint
    app = create_app(db=db, llm=llm, memory_service=mem, checkpoint_db_path=cp)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        rec_resp = await client.post(f"/api/tasks/{task['id']}/recover", params={"tenant_id": "t_obs"})
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()
        assert rec_data["status"] == "completed"
        assert rec_data["recovered_from_checkpoint"] is True
        assert "writer" in rec_data["resumed_nodes"]
        assert rec_data["review_report"]["passed"] is True
        assert "[E1]" in rec_data["saved_draft"]["content"]

        # CRITICAL PROOF: upstream `planner` was NOT re-executed on recovery!
        assert llm.planner_calls == 1
        assert llm.writer_calls == 2

        # Already-completed task cannot be recovered again (409 Conflict)
        dup_rec = await client.post(f"/api/tasks/{task['id']}/recover", params={"tenant_id": "t_obs"})
        assert dup_rec.status_code == 409

        # 3. Inspect hierarchical waterfall trace tree endpoint
        trace_resp = await client.get(f"/api/tasks/{task['id']}/trace", params={"tenant_id": "t_obs"})
        assert trace_resp.status_code == 200
        tree = trace_resp.json()["trace_tree"]
        assert len(tree["trace_id"]) == 32
        assert tree["error_spans"] == 1
        assert tree["span_count"] >= 8
        assert any(s["route_decision"] == "checkpoint_recovered" for s in tree["spans"])
        # Verify parallel Send() section_researcher spans inherit parent trace_id and parent_span_id
        sec_spans = [s for s in tree["spans"] if s["node_name"] == "section_researcher"]
        assert sec_spans
        assert all(s["trace_id"] == tree["trace_id"] and s["parent_span_id"] for s in sec_spans)

        # 4. Inspect global Observability SLI summary endpoint
        obs_resp = await client.get("/api/observability/summary", params={"tenant_id": "t_obs"})
        assert obs_resp.status_code == 200
        obs = obs_resp.json()
        assert obs["tasks"]["total"] == 1
        assert obs["tasks"]["success_rate_pct"] == 100.0
        assert obs["tasks"]["recovered_from_checkpoint_count"] == 1
        assert obs["spans"]["failed"] == 1
        assert "writer" in obs["spans"]["latency_by_node"]
        assert "p95_ms" in obs["spans"]["latency_by_node"]["writer"]
        assert obs["tokens_and_cost"]["prefix_cache_hit_rate_pct"] > 0

        # 5. Inspect Prometheus exposition /metrics endpoint
        prom_resp = await client.get("/metrics")
        assert prom_resp.status_code == 200
        prom_text = prom_resp.text
        assert "writer_agent_checkpoint_recoveries_total 1" in prom_text
        assert 'writer_agent_node_latency_p95_ms{node="writer"}' in prom_text
        assert "writer_agent_prefix_cache_hit_rate_pct" in prom_text


@pytest.mark.asyncio
async def test_eval_benchmark_metrics_and_ci_regression_gate():
    report = await execute_benchmark(write_files=False)
    v2 = report["summary"]["v2"]
    assert v2["overall_pass_rate"] == 100.0
    assert v2["fabricated_citation_rate"] == 0.0
    assert v2["p95_latency_ms"] >= v2["p50_latency_ms"] >= 0.0
    assert v2["cache_hit_rate_pct"] > 0.0

    # Gate passes on healthy v2
    gate_ok = evaluate_regression_gate(report)
    assert gate_ok["passed"] is True
    assert gate_ok["failures"] == []

    # Gate fails explicitly when quality degrades
    degraded = {
        "summary": {
            "v2": {
                **v2,
                "overall_pass_rate": 91.7,
                "fabricated_citation_rate": 8.3,
            }
        }
    }
    gate_fail = evaluate_regression_gate(degraded)
    assert gate_fail["passed"] is False
    assert len(gate_fail["failures"]) == 2
