"""Tests for v3 Multi-Agent Production Guardrails & Observability.

Covers:
1. Per-role least-privilege tool RBAC (AGENT_TOOL_POLICY).
2. Stagnation circuit breaker (prevents infinite non-improving critique loops).
3. Budget circuit breaker (enforces max_cost_cny hard stop).
4. Dual-track gap_researcher routing (missing evidence triggers fresh MCP retrieval).
5. Deterministic Send() fan-in citation ordering + partial section failure isolation.
6. Structured Output retry guard (recovers from malformed JSON and aggregates tokens).
7. Full-chain agent_traces ledger persistence and API exposure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from writer_agent.agents.schemas import AGENT_TOOL_POLICY, OutlinePlan
from writer_agent.agents.v2_langgraph import run_v2_start
from writer_agent.api.app import create_app
from writer_agent.config import settings
from writer_agent.db import AppDatabase
from writer_agent.llm import LLMGateway, LLMResponse
from writer_agent.mcp_kb.server import ScopedMCPToolClient
from writer_agent.mcp_kb.store import KnowledgeBaseStore
from writer_agent.memory.service import SemanticMemoryService


def test_per_role_tool_rbac_enforces_least_privilege():
    gap_client = ScopedMCPToolClient(
        tenant_id="t1",
        brand_code="nebula_cloud",
        allowed_tools=set(AGENT_TOOL_POLICY["gap_researcher"]),
    )
    res = gap_client.call_tool("search_brand_facts", {"query": "SLA-99.95%"})
    assert res["hits"]

    with pytest.raises(PermissionError, match="not allowed"):
        gap_client.call_tool("read_wiki_page", {"slug": "overview"})

    writer_client = ScopedMCPToolClient(
        tenant_id="t1",
        brand_code="nebula_cloud",
        allowed_tools=set(AGENT_TOOL_POLICY["writer"]),
    )
    with pytest.raises(PermissionError, match="not allowed"):
        writer_client.call_tool("search_brand_facts", {"query": "NC-H20-8X"})


class _StagnantReviewerLLM(LLMGateway):
    """Always returns an unimproved failure score to trigger the stagnation circuit breaker."""

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        ctx = mock_context or {}
        if ctx.get("kind") == "reviewer":
            payload = {
                "passed": False,
                "score": 55.0,
                "citation_count": 3,
                "redline_violations": [],
                "unsupported_claims": ["持续未修复的风格问题"],
                "revision_instructions": ["请继续精简措辞"],
                "summary": "仍未通过",
                "missing_evidence_queries": [],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                model=route.model,
                prompt_tokens=200,
                completion_tokens=100,
            )
        return await super().complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            mock_context=mock_context,
        )


@pytest.mark.asyncio
async def test_stagnation_circuit_breaker_halts_oscillating_loop(tmp_path: Path):
    db = AppDatabase(tmp_path / "stag.db")
    cp = tmp_path / "stag_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Stagnation test")
    db.add_message(task_id=task["id"], role="user", content="写一篇星云智算介绍")

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request="写一篇星云智算介绍",
        require_human_approval=False,
        max_revisions=4,
        db=db,
        llm=_StagnantReviewerLLM(),
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    # Halts after 2 non-improving review rounds instead of running all 4+1 rounds!
    assert len(res["review_history"]) == 2
    assert res["termination_reason"] == "stagnation_detected"
    assert res["review_report"]["termination_reason"] == "stagnation_detected"


@pytest.mark.asyncio
async def test_budget_circuit_breaker_enforces_max_cost_cny(tmp_path: Path):
    db = AppDatabase(tmp_path / "budget.db")
    cp = tmp_path / "budget_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Budget test")
    prompt = "写一篇宣传稿，强调 100%零宕机。"
    db.add_message(task_id=task["id"], role="user", content=prompt)

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request=prompt,
        require_human_approval=False,
        max_revisions=3,
        max_cost_cny=0.0001,  # tiny budget forces immediate circuit break on first failure
        db=db,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    assert len(res["review_history"]) == 1
    assert res["termination_reason"] == "budget_exceeded"


class _GapResearchTriggerLLM(LLMGateway):
    """Requests targeted gap research on round 0, then passes on round 1."""

    def __init__(self) -> None:
        self.review_calls = 0

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        ctx = mock_context or {}
        if ctx.get("kind") == "reviewer":
            self.review_calls += 1
            if self.review_calls == 1:
                payload = {
                    "passed": False,
                    "score": 72.0,
                    "citation_count": 4,
                    "redline_violations": [],
                    "unsupported_claims": ["缺少等保三级备案号核验"],
                    "revision_instructions": ["补充 MLPS-3-BJ-202509 官方备案编号"],
                    "summary": "缺少关键合规证据，需要补查知识库",
                    "missing_evidence_queries": ["MLPS-3-BJ-202509 等保三级"],
                }
            else:
                payload = {
                    "passed": True,
                    "score": 97.0,
                    "citation_count": 8,
                    "redline_violations": [],
                    "unsupported_claims": [],
                    "revision_instructions": [],
                    "summary": "补查证据并修订后审校通过",
                    "missing_evidence_queries": [],
                }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                model=route.model,
                prompt_tokens=200,
                completion_tokens=100,
            )
        return await super().complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            mock_context=mock_context,
        )


@pytest.mark.asyncio
async def test_dual_track_gap_researcher_routing_and_trace_ledger(tmp_path: Path):
    db = AppDatabase(tmp_path / "gap.db")
    cp = tmp_path / "gap_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Gap research")
    db.add_message(task_id=task["id"], role="user", content="写星云智算合规指南")

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request="写星云智算合规指南",
        require_human_approval=False,
        max_revisions=2,
        db=db,
        llm=_GapResearchTriggerLLM(),
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    assert res["termination_reason"] == "passed"
    assert res["state"]["gap_research_count"] == 1

    trace_nodes = [t["node_name"] for t in res["traces"]]
    assert "gap_researcher" in trace_nodes
    assert any(t.get("route_decision") == "gap_research" for t in res["traces"])
    assert any(t.get("route_decision") == "passed" for t in res["traces"])

    # Verify traces are exposed via GET /api/tasks/{task_id}
    app = create_app(db=db, checkpoint_db_path=cp)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(f"/api/tasks/{task['id']}", params={"tenant_id": "t1"})
        assert resp.status_code == 200
        assert len(resp.json()["traces"]) == len(res["traces"])


class _FlakyStructuredLLM(LLMGateway):
    """Returns broken JSON on attempt 1 and valid OutlinePlan on attempt 2."""

    def __init__(self) -> None:
        self.attempts = 0

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        self.attempts += 1
        if self.attempts == 1:
            return LLMResponse(content="NOT VALID JSON {{{", model=route.model, prompt_tokens=100, completion_tokens=20)
        return LLMResponse(
            content=json.dumps({"title": "Recovered Plan", "angle": "ok", "target_words": 1000, "sections": []}),
            model=route.model,
            prompt_tokens=150,
            completion_tokens=60,
        )


@pytest.mark.asyncio
async def test_complete_structured_retry_guard_recovers_and_sums_tokens():
    flaky = _FlakyStructuredLLM()
    route = settings.resolve_route("planner")
    model, agg_resp = await flaky.complete_structured(
        route=route,
        system_prompt="plan",
        user_prompt="topic",
        schema_cls=OutlinePlan,
        max_retries=2,
    )
    assert flaky.attempts == 2
    assert model.title == "Recovered Plan"
    assert agg_resp.prompt_tokens == 250
    assert agg_resp.completion_tokens == 80


class _FlakyKBStore(KnowledgeBaseStore):
    """Injects a failure on one specific section query to test partial-failure isolation."""

    def get_brand(self, brand_code: str):
        return super().get_brand(brand_code)


@pytest.mark.asyncio
async def test_partial_section_failure_isolation_and_deterministic_fan_in(tmp_path: Path, monkeypatch):
    from writer_agent.mcp_kb.store import ScopedKnowledgeAccess

    orig_search = ScopedKnowledgeAccess.search_brand_facts

    def flaky_search(self, query: str, *, top_k: int = 5, requested_brand: str | None = None):
        if "客户落地案例" in query:
            raise RuntimeError("Simulated transient search timeout on sec4")
        return orig_search(self, query, top_k=top_k, requested_brand=requested_brand)

    monkeypatch.setattr(ScopedKnowledgeAccess, "search_brand_facts", flaky_search)

    db = AppDatabase(tmp_path / "partial.db")
    cp = tmp_path / "partial_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Partial fail")
    db.add_message(task_id=task["id"], role="user", content="写一篇星云智算介绍")

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request="写一篇星云智算介绍",
        require_human_approval=False,
        db=db,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    # Sibling sections still produced evidence while sec4 failure was cleanly isolated
    assert len(res["evidence"]) >= 3
    assert len(res["state"]["research_errors"]) == 1
    assert res["state"]["research_errors"][0]["section_id"] == "sec4"

    # Deterministic ordering: sorted by (section_id, chunk_id)
    pairs = [(e["section_id"], e["chunk_id"]) for e in res["evidence"]]
    assert pairs == sorted(pairs)


def test_review_report_coerces_rich_dict_items_from_reasoning_models():
    from writer_agent.agents.schemas import ReviewReport

    report = ReviewReport.model_validate(
        {
            "passed": False,
            "score": 68.0,
            "redline_violations": ["100%零宕机"],
            "unsupported_claims": [{"claim": "夸大表述", "reason": "无证据支持"}],
            "revision_instructions": [{"priority": "high", "instruction": "删除绝对化用语"}],
            "missing_evidence_queries": [{"query": "SLA 赔偿条款"}],
        }
    )
    assert report.redline_violations[0]["matched_text"] == "100%零宕机"
    assert "夸大表述" in report.unsupported_claims[0]
    assert "删除绝对化用语" in report.revision_instructions[0]
    assert report.missing_evidence_queries == ["SLA 赔偿条款"]
