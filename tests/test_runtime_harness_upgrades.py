"""Tests for Production Agent Runtime Harness Upgrades:

Covers:
1. Structure-Aware Markdown chunking (8-row table header repetition + PK competitor isolation).
2. Invocation-level ToolCallDedupCache & ToolLoopGuardError breaker.
3. Remote MCP exponential backoff retry on 429/502/503/timeout vs fail-fast on 401.
4. Anti-False-Completion code-level citation anchor verifier (blocks fabricated `[E99]` or 0 citations
   even if a Reviewer LLM hallucinates `passed=True`).
5. Best-Draft snapshot tracking & automatic rollback when circuit breaker halts a degraded revision.
6. Prefix-Cache-friendly prompt decoupling (byte-identical System Prefix across revisions & tasks).
7. Progressive Disclosure & Tool RAG Router over 60+ tools (security filtering + 70%+ token savings).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from writer_agent.agents.v2_langgraph import run_v2_start
from writer_agent.agents.verifiers import build_writer_prompts, verify_citations_and_anchors
from writer_agent.db import AppDatabase
from writer_agent.llm import LLMGateway, LLMResponse
from writer_agent.mcp_kb.dedup import ToolCallDedupCache, ToolLoopGuardError
from writer_agent.mcp_kb.remote_client import (
    RemoteMCPKnowledgeStore,
    RemoteMCPTransport,
    RemoteScopedMCPToolClient,
)
from writer_agent.mcp_kb.retrieval_guard import guarded_search
from writer_agent.mcp_kb.server import ScopedMCPToolClient
from writer_agent.mcp_kb.store import ScopedKnowledgeAccess, _split_markdown_sections
from writer_agent.mcp_kb.tool_router import ProgressiveToolRegistry, ToolSpec
from writer_agent.memory.service import SemanticMemoryService


def test_structure_aware_table_split_and_pk_isolation_in_local_store():
    md = (
        "# 产品手册\n\n"
        "## 机型目录\n\n"
        "| SKU | 显存 | 价格 |\n"
        "|---|---|---|\n"
        + "\n".join(f"| NC-GPU-{i:02d} | 8x96GB | {50000 + i * 1000} |" for i in range(1, 13))
        + "\n\n## 竞品对比（PK）\n\n"
        "友商 Rival-9000 价格虚高，仅做内部对比。\n"
    )
    chunks = _split_markdown_sections(
        brand_code="nebula_cloud",
        source_type="doc",
        doc_slug="spec",
        raw_text=md,
        max_table_rows=8,
    )
    table_chunks = [c for c in chunks if "| SKU | 显存 | 价格 |" in c.content]
    assert len(table_chunks) == 2
    assert "NC-GPU-01" in table_chunks[0].content
    assert "NC-GPU-12" in table_chunks[1].content
    assert all(c.content.startswith("[产品手册 > 机型目录") for c in table_chunks)

    pk_chunks = [c for c in chunks if c.is_competitor_pk]
    assert len(pk_chunks) == 1

    # guarded_search with exclude_competitor_pk=True blocks Rival-9000
    filtered = guarded_search("Rival-9000 竞品", chunks, exclude_competitor_pk=True)
    assert all("Rival-9000" not in h.chunk.content for h in filtered.hits)


def test_tool_call_dedup_cache_and_loop_guard(monkeypatch):
    calls = 0
    orig = ScopedKnowledgeAccess.search_brand_facts

    def counting_search(self, query: str, *, top_k: int = 5, requested_brand: str | None = None):
        nonlocal calls
        calls += 1
        return orig(self, query, top_k=top_k, requested_brand=requested_brand)

    monkeypatch.setattr(ScopedKnowledgeAccess, "search_brand_facts", counting_search)

    cache = ToolCallDedupCache(max_identical_calls=3)
    client = ScopedMCPToolClient(
        tenant_id="t1",
        brand_code="nebula_cloud",
        dedup_cache=cache,
    )

    r1 = client.call_tool("search_brand_facts", {"query": "SLA-99.95%", "top_k": 3})
    r2 = client.call_tool("search_brand_facts", {"top_k": 3, "query": "SLA-99.95%"})  # different key order -> same hash!
    r3 = client.call_tool("search_brand_facts", {"query": "SLA-99.95%", "top_k": 3})
    assert calls == 1  # underlying search executed ONCE
    assert r1 == r2 == r3
    assert client.call_log[0]["cache_hit"] is False
    assert client.call_log[1]["cache_hit"] is True
    assert cache.stats()["cache_hits"] == 2

    # 4th identical repeat trips the loop guard
    with pytest.raises(ToolLoopGuardError, match="Tool loop guard triggered"):
        client.call_tool("search_brand_facts", {"query": "SLA-99.95%", "top_k": 3})
    assert cache.stats()["loop_blocks"] == 1


def test_remote_mcp_exponential_backoff_retry_dedup_and_fail_fast():
    attempts = 0
    sleeps: list[float] = []

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"serverInfo": {"name": "mock"}}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "search_brand_facts"}]}})
        if method == "tools/call":
            attempts += 1
            if attempts <= 2:
                return httpx.Response(503, text="Temporary upstream overload")
            payload = {"hits": [{"chunk_id": "nc:1", "title": "SLA", "content": "SLA-99.95%"}], "diagnostics": {}}
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"structuredContent": payload}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(flaky_handler))
    transport = RemoteMCPTransport(
        url="http://mock-mcp.local/mcp",
        http_client=http_client,
        max_retries=2,
        backoff_base_s=0.15,
        sleep_fn=sleeps.append,
    )
    store = RemoteMCPKnowledgeStore(dialect="standard", transport=transport)
    scoped = RemoteScopedMCPToolClient(tenant_id="t1", brand_code="nebula_cloud", store=store)

    res1 = scoped.call_tool("search_brand_facts", {"query": "SLA-99.95%"})
    res2 = scoped.call_tool("search_brand_facts", {"query": "SLA-99.95%"})  # served by dedup cache!
    assert attempts == 3  # 2 retries + 1 success; second call did NOT hit transport
    assert sleeps == [0.15, 0.3]
    assert transport.retry_count == 2
    assert res1 == res2
    assert scoped.call_log[-1]["cache_hit"] is True

    # Non-retryable 401 must fail fast with 0 retries
    auth_sleeps: list[float] = []
    auth_calls = 0

    def unauth_handler(request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, text="Unauthorized")

    unauth_transport = RemoteMCPTransport(
        url="http://mock-mcp.local/mcp",
        http_client=httpx.Client(transport=httpx.MockTransport(unauth_handler)),
        max_retries=3,
        backoff_base_s=0.1,
        sleep_fn=auth_sleeps.append,
    )
    with pytest.raises(httpx.HTTPStatusError):
        unauth_transport.list_tools()
    assert auth_calls == 1
    assert auth_sleeps == []


class _HallucinatingCompletionLLM(LLMGateway):
    """Round 0 writer fabricates `[E99]`, reviewer LLM hallucinates `passed=True`!

    Code-level verifier MUST reject Round 0 and force Writer to emit valid `[E1]` on Round 1.
    """

    def __init__(self) -> None:
        self.writer_rounds = 0

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        ctx = mock_context or {}
        if ctx.get("kind") == "writer":
            self.writer_rounds += 1
            if self.writer_rounds == 1:
                return LLMResponse(
                    content="# 星云智算介绍\n\n星云智算支持高并发推理与 SLA-99.95% 协议 [E99]。",
                    model=route.model,
                    prompt_tokens=200,
                    completion_tokens=80,
                )
            return LLMResponse(
                content="# 星云智算介绍\n\n星云智算支持高并发推理与 SLA-99.95% 协议 [E1]。",
                model=route.model,
                prompt_tokens=210,
                completion_tokens=85,
            )
        if ctx.get("kind") == "reviewer":
            # Reviewer LLM falsely claims passed=True on every round!
            payload = {
                "passed": True,
                "score": 98.0,
                "citation_count": 1,
                "redline_violations": [],
                "unsupported_claims": [],
                "revision_instructions": [],
                "summary": "LLM 误判为已完成",
                "missing_evidence_queries": [],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                model=route.model,
                prompt_tokens=150,
                completion_tokens=60,
            )
        return await super().complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            mock_context=mock_context,
        )


@pytest.mark.asyncio
async def test_anti_false_completion_blocks_hallucinated_citations(tmp_path: Path):
    # Direct unit test of verifier
    check = verify_citations_and_anchors("参数来自 [E1] 和编造的 [E99]", [{"evidence_id": "E1"}])
    assert check["passed"] is False
    assert check["fabricated_citations"] == ["E99"]

    zero_check = verify_citations_and_anchors("没有任何引用标注的正文", [{"evidence_id": "E1"}])
    assert zero_check["passed"] is False

    # End-to-end LangGraph verification: Reviewer LLM says passed=True on Round 0,
    # but deterministic citation verifier overrides passed=False and forces Round 1 fix!
    db = AppDatabase(tmp_path / "afc.db")
    cp = tmp_path / "afc_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Anti false completion")
    db.add_message(task_id=task["id"], role="user", content="写星云智算介绍")

    llm = _HallucinatingCompletionLLM()
    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request="写星云智算介绍",
        require_human_approval=False,
        max_revisions=2,
        db=db,
        llm=llm,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    assert len(res["review_history"]) == 2
    assert res["review_history"][0]["passed"] is False
    assert res["review_history"][0]["citation_verification"]["fabricated_citations"] == ["E99"]
    assert res["review_history"][1]["passed"] is True
    assert "[E99]" not in res["saved_draft"]["content"]
    assert "[E1]" in res["saved_draft"]["content"]


class _RegressingRevisionLLM(LLMGateway):
    """Round 0 scores 84 (minor style nit), Round 1 regresses to 40 with a redline violation."""

    def __init__(self) -> None:
        self.writer_calls = 0
        self.review_calls = 0

    async def complete(self, *, route, system_prompt, user_prompt, json_mode=False, mock_context=None):
        ctx = mock_context or {}
        if ctx.get("kind") == "writer":
            self.writer_calls += 1
            if self.writer_calls == 1:
                return LLMResponse(
                    content="# 优质首版草稿\n\n星云智算提供 SLA-99.95% 保障与 NC-H20-8X 机型 [E1]。",
                    model=route.model,
                    prompt_tokens=200,
                    completion_tokens=80,
                )
            return LLMResponse(
                content="# 改崩的次版草稿\n\n星云智算承诺 100%零宕机 [E1]。",
                model=route.model,
                prompt_tokens=200,
                completion_tokens=80,
            )
        if ctx.get("kind") == "reviewer":
            self.review_calls += 1
            if self.review_calls == 1:
                payload = {
                    "passed": False,
                    "score": 84.0,
                    "citation_count": 1,
                    "redline_violations": [],
                    "unsupported_claims": ["语气可再精简"],
                    "revision_instructions": ["精简措辞"],
                    "summary": "接近通过",
                    "missing_evidence_queries": [],
                }
            else:
                payload = {
                    "passed": False,
                    "score": 40.0,
                    "citation_count": 1,
                    "redline_violations": [],
                    "unsupported_claims": ["严重改崩"],
                    "revision_instructions": ["删除违规词"],
                    "summary": "修订退化",
                    "missing_evidence_queries": [],
                }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                model=route.model,
                prompt_tokens=150,
                completion_tokens=60,
            )
        return await super().complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            mock_context=mock_context,
        )


@pytest.mark.asyncio
async def test_best_draft_rollback_on_circuit_breaker_regression(tmp_path: Path):
    db = AppDatabase(tmp_path / "rollback.db")
    cp = tmp_path / "rollback_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Rollback test")
    db.add_message(task_id=task["id"], role="user", content="写一篇星云智算简介")

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request="写一篇星云智算简介",
        require_human_approval=False,
        max_revisions=3,
        db=db,
        llm=_RegressingRevisionLLM(),
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    assert res["termination_reason"] == "stagnation_detected"
    assert res["review_report"]["rolled_back_to_best"] is True
    assert res["review_report"]["best_round"] == 0
    assert res["review_report"]["score"] == 84.0
    assert "优质首版草稿" in res["saved_draft"]["content"]
    assert "100%零宕机" not in res["saved_draft"]["content"]


def test_prefix_cache_friendly_prompt_stability_across_revisions_and_tasks():
    boundaries = {
        "tone": "专业克制",
        "approved_claims": ["SLA-99.95%"],
        "redlines": [{"pattern": "100%零宕机", "reason": "禁止绝对化"}],
    }
    core_mem = "## 核心记忆（Core Memory - 始终生效）\n- 【合规/红线约束】对外仅引用 ISO-27001-NC-2026"

    sys_r0, user_r0, hash_r0 = build_writer_prompts(
        brand_name="星云智算",
        boundaries=boundaries,
        core_memory_block=core_mem,
        archival_memory_block="## 场景偏好记忆\n- 这次用清单",
        user_request="任务 A：写算力选型指南",
        human_notes="强调合规",
        outline={"title": "大纲 A", "sections": []},
        evidence=[{"evidence_id": "E1", "content": "证据 A"}],
        revision_count=0,
    )
    sys_r1, user_r1, hash_r1 = build_writer_prompts(
        brand_name="星云智算",
        boundaries=boundaries,
        core_memory_block=core_mem,
        archival_memory_block="## 场景偏好记忆\n- 另一任务偏好 FAQ",
        user_request="任务 B：写合规白皮书",
        human_notes="",
        outline={"title": "大纲 B", "sections": []},
        evidence=[{"evidence_id": "E1", "content": "证据 B"}],
        revision_count=1,
        review_feedback={"revision_instructions": ["补充引用 [E1]"]},
        previous_draft="草稿旧版",
    )
    # System Prefix MUST be byte-for-byte identical across tasks & revisions for KV Prefix Caching!
    assert sys_r0 == sys_r1
    assert hash_r0 == hash_r1
    assert "这次用清单" not in sys_r0
    assert "这次用清单" in user_r0
    assert "任务 A：写算力选型指南" in user_r0
    assert "补充引用 [E1]" in user_r1


def test_progressive_tool_registry_tool_rag_lazy_loading_and_token_savings():
    registry = ProgressiveToolRegistry()
    domains = ["knowledge_base", "billing", "compliance", "analytics", "crm", "devops"]
    # Register 60 realistic read-only tools with detailed JSON schemas
    for idx in range(60):
        dom = domains[idx % len(domains)]
        registry.register(
            ToolSpec(
                name=f"{dom}_tool_{idx:02d}",
                domain=dom,
                short_summary=f"Inspect {dom} resource metric #{idx:02d} and return structured audit rows.",
                tags=(dom, f"metric_{idx:02d}", "audit"),
                input_schema={
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "description": "Tenant identifier enforced by server"},
                        "brand_code": {"type": "string", "description": "Brand code scoped to active session"},
                        "filter_expr": {"type": "string", "description": "Optional structured filter expression"},
                        "start_date": {"type": "string", "format": "date", "description": "ISO start date"},
                        "end_date": {"type": "string", "format": "date", "description": "ISO end date"},
                        "page_size": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                    },
                    "required": ["brand_code"],
                },
            )
        )
    # Register target compliance tool + 2 dangerous mutating/admin tools
    registry.register(
        ToolSpec(
            name="verify_iso_certificate",
            domain="compliance",
            short_summary="Verify active ISO-27001 / SOC2 certificate IDs and expiration dates.",
            tags=("iso", "certificate", "合规", "证书", "审计"),
            input_schema={
                "type": "object",
                "properties": {"certificate_id": {"type": "string", "description": "Exact certificate code"}},
                "required": ["certificate_id"],
            },
        )
    )
    registry.register(
        ToolSpec(
            name="drop_brand_database",
            domain="devops",
            short_summary="DANGEROUS: Drop entire tenant knowledge database.",
            read_only=False,
            risk_level="admin",
        )
    )
    registry.register(
        ToolSpec(
            name="publish_live_wiki",
            domain="knowledge_base",
            short_summary="Mutate live Wiki without approval.",
            read_only=False,
            risk_level="write",
        )
    )

    # 1. Compact index excludes mutating/admin tools and is deterministic
    compact = registry.render_compact_index(read_only_only=True)
    assert "verify_iso_certificate" in compact
    assert "drop_brand_database" not in compact
    assert "publish_live_wiki" not in compact

    # 2. Tool RAG discovers `verify_iso_certificate` at rank #1
    hits = registry.search_tools("核验 ISO 合规 证书 certificate", top_k=5, read_only_only=True)
    assert hits
    assert hits[0]["name"] == "verify_iso_certificate"
    assert all(h["name"] not in {"drop_brand_database", "publish_live_wiki"} for h in hits)

    # 3. Lazy schema loading returns requested read-only schema and blocks dangerous write/admin tools
    loaded = registry.load_tool_schemas(
        ["verify_iso_certificate", "drop_brand_database", "publish_live_wiki", "nonexistent_tool"],
        max_batch=5,
        read_only_only=True,
    )
    assert [s["name"] for s in loaded["loaded"]] == ["verify_iso_certificate"]
    assert {b["name"] for b in loaded["blocked"]} == {"drop_brand_database", "publish_live_wiki"}
    assert loaded["missing"] == ["nonexistent_tool"]

    # 4. Quantify context savings across 61 read-only tools when lazily loading 2 tools
    savings = registry.estimate_context_savings(["verify_iso_certificate", "compliance_tool_02"])
    assert savings["total_permitted_tools"] == 61
    assert savings["loaded_tools_count"] == 2
    assert savings["reduction_pct"] >= 65.0
