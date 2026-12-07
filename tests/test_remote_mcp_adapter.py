"""Offline unit & integration tests for Read-Only Remote MCP Knowledge Adapter."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from writer_agent.agents.schemas import AGENT_TOOL_POLICY
from writer_agent.agents.v2_langgraph import run_v2_start
from writer_agent.db import AppDatabase
from writer_agent.mcp_kb.remote_client import (
    RemoteMCPKnowledgeStore,
    RemoteMCPTransport,
    RemoteScopedMCPToolClient,
)
from writer_agent.memory.service import SemanticMemoryService


def _sse_response(payload: dict, *, session_id: str | None = None) -> httpx.Response:
    headers = {"content-type": "text/event-stream"}
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    body = f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    return httpx.Response(200, headers=headers, text=body)


def _build_doc2geo_mock_transport(captured_headers: list[dict], captured_calls: list[dict]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        msg = json.loads(request.content.decode("utf-8"))
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            return _sse_response(
                {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}},
                session_id="sess-doc2geo-01",
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return _sse_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {"name": "list_clients"},
                            {"name": "get_client_summary"},
                            {"name": "search_rag"},
                            {"name": "write_cypher"},
                        ]
                    },
                }
            )
        if method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            captured_calls.append({"name": name, "args": args})
            if name == "list_clients":
                payload = [{"client_id": "demo_remote_cloud", "entity_count": 42, "edge_count": 88}]
            elif name == "get_client_summary":
                payload = {
                    "client_id": args["client_id"],
                    "version": "v1",
                    "node_count": 42,
                    "edge_count": 88,
                    "fact_count": 12,
                    "entities": [{"id": "e1", "name": "边缘安全加速", "type": "product"}],
                    "topics": ["安全防护"],
                    "documents": ["spec_2026.docx"],
                }
            elif name == "search_rag":
                payload = {
                    "client_id": args["client_id"],
                    "query": args["query"],
                    "results": [
                        {
                            "id": "rag_chunk_01",
                            "subject": "核心合规与可用性",
                            "field": "正式资料",
                            "value": "已通过 ISO-27001-NC-2026 认证，提供 SLA-99.95% 服务保障（旧版 ISO-27001-NC-2023 已废止）。",
                        }
                    ],
                }
            else:
                return httpx.Response(400, json={"error": f"unexpected tool {name}"})
            return _sse_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
                }
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_remote_transport_blocks_mutating_tools_before_network():
    called = []

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(fail_if_called))
    transport = RemoteMCPTransport("http://remote-mcp.local/mcp", http_client=client)

    for forbidden in ("write_cypher", "insert_rag", "delete_rag", "drop_database"):
        with pytest.raises(PermissionError, match="blocked"):
            transport.call_tool_raw(forbidden, {"query": "DELETE (n)"})

    assert called == [], "Forbidden mutating tools must never hit the network"


def test_doc2geo_auto_detect_sse_session_and_retrieval_guard():
    headers_log: list[dict] = []
    calls_log: list[dict] = []
    http_client = httpx.Client(transport=_build_doc2geo_mock_transport(headers_log, calls_log))
    store = RemoteMCPKnowledgeStore(url="http://remote-mcp.local/mcp", dialect="auto", http_client=http_client)

    assert store.dialect == "doc2geo"
    assert store.transport.session_id == "sess-doc2geo-01"
    # Subsequent requests propagate Mcp-Session-Id header
    assert any(h.get("mcp-session-id") == "sess-doc2geo-01" for h in headers_log[1:])

    brands = store.list_brands()
    assert len(brands) == 1
    assert brands[0]["brand_code"] == "demo_remote_cloud"

    scoped = RemoteScopedMCPToolClient(
        tenant_id="t1",
        brand_code="demo_remote_cloud",
        store=store,
        allowed_tools=set(AGENT_TOOL_POLICY["section_researcher"]),
    )
    res = scoped.call_tool("search_brand_facts", {"query": "核对 ISO-27001-NC-2026 与 SLA-99.95%", "top_k": 3})
    assert len(res["hits"]) == 1
    assert "ISO-27001-NC-2026" in res["diagnostics"]["matched_exact_ids"]
    assert any("ISO-27001-NC-2023" in w for w in res["diagnostics"]["near_miss_warnings"])

    # Scope guard blocks cross-brand override
    with pytest.raises(PermissionError, match="Scope guard blocked"):
        scoped.call_tool("search_brand_facts", {"query": "价格", "client_id": "other_client"})

    # Per-role RBAC blocks unauthorized tool
    with pytest.raises(PermissionError, match="not allowed"):
        scoped.call_tool("get_brand_boundaries")


def test_standard_dialect_pins_customer_code():
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        msg = json.loads(request.content.decode("utf-8"))
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "search_brand_facts"}]}},
            )
        if method == "tools/call":
            calls.append(msg["params"])
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps({"hits": []})}]},
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    store = RemoteMCPKnowledgeStore(url="http://std-mcp.local/mcp", dialect="auto", http_client=http_client)
    assert store.dialect == "standard"

    scoped = RemoteScopedMCPToolClient(tenant_id="t1", brand_code="acme_corp", store=store)
    scoped.call_tool("search_brand_facts", {"query": "SLA", "top_k": 2})
    assert calls[-1]["name"] == "search_brand_facts"
    assert calls[-1]["arguments"]["customer_code"] == "acme_corp"


@pytest.mark.asyncio
async def test_v2_langgraph_runs_end_to_end_against_remote_mcp_store(tmp_path: Path):
    headers_log: list[dict] = []
    calls_log: list[dict] = []
    http_client = httpx.Client(transport=_build_doc2geo_mock_transport(headers_log, calls_log))
    remote_store = RemoteMCPKnowledgeStore(url="http://remote-mcp.local/mcp", dialect="auto", http_client=http_client)

    db = AppDatabase(tmp_path / "remote_e2e.db")
    cp = tmp_path / "remote_e2e_cp.db"
    mem = SemanticMemoryService(db=db)
    task = db.create_task(tenant_id="t1", brand_code="demo_remote_cloud", title="Remote MCP E2E")
    db.add_message(task_id=task["id"], role="user", content="写一篇远程客户合规与安全加速介绍")

    res = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="demo_remote_cloud",
        user_request="写一篇远程客户合规与安全加速介绍",
        require_human_approval=False,
        db=db,
        kb_store=remote_store,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert res["status"] == "completed"
    assert res["evidence"], "Expected evidence gathered via remote MCP"
    assert any(c["name"] == "search_rag" and c["args"]["client_id"] == "demo_remote_cloud" for c in calls_log)
