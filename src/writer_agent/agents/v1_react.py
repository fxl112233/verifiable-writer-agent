"""v1 Single-Agent ReAct Baseline (used for direct A/B comparison against v2 LangGraph).

Architecture:
    preheat(boundaries + wiki_index) -> single search -> single-pass writer -> save draft
No Human-in-the-Loop outline approval, no parallel per-section research fan-out,
and no independent Fact-Checker / Redline revision loop.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from writer_agent.config import settings
from writer_agent.db import AppDatabase, default_db
from writer_agent.llm import LLMGateway, default_llm
from writer_agent.mcp_kb.server import get_default_kb_store, make_tool_client
from writer_agent.mcp_kb.store import KnowledgeBaseStore
from writer_agent.memory.service import SemanticMemoryService, default_memory_service

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]] | None


async def _emit(cb: EventCallback, event: str, data: dict[str, Any]) -> None:
    if cb is not None:
        await cb(event, data)


async def run_v1_baseline(
    *,
    task_id: str,
    tenant_id: str,
    brand_code: str,
    user_request: str,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    on_event: EventCallback = None,
) -> dict[str, Any]:
    """Run single-pass v1 ReAct writer and persist draft + usage."""
    db = db or default_db
    llm = llm or default_llm
    kb_store = kb_store or get_default_kb_store()
    memory_service = memory_service or default_memory_service

    mcp_client = make_tool_client(
        tenant_id=tenant_id,
        brand_code=brand_code,
        store=kb_store,
    )

    await _emit(on_event, "node_start", {"node": "v1_preheat", "label": "单 Agent 预热与检索"})
    boundaries = mcp_client.call_tool("get_brand_boundaries")
    search_res = mcp_client.call_tool("search_brand_facts", {"query": user_request, "top_k": 4})
    memory_block, active_memories = memory_service.recall_block(
        tenant_id=tenant_id, brand_code=brand_code
    )

    evidence = [
        {
            "evidence_id": f"E{idx}",
            "section_id": "v1",
            "chunk_id": h["chunk_id"],
            "title": h["title"],
            "content": h["content"],
            "exact_ids": h.get("exact_id_hits", []),
            "near_miss_warnings": [],
        }
        for idx, h in enumerate(search_res.get("hits", []), start=1)
    ]
    await _emit(
        on_event,
        "node_end",
        {"node": "v1_preheat", "evidence_count": len(evidence), "memory_count": len(active_memories)},
    )

    await _emit(on_event, "node_start", {"node": "v1_writer", "label": "单次成稿（无独立审校）"})
    route = settings.resolve_route("writer")
    system_prompt = (
        f"你是品牌 {boundaries['brand_name']} 的内容写作助手。严格依据给定资料撰写 Markdown 文章，标注 [E1] 等引用。\n"
        f"品牌口径：{json.dumps(boundaries.get('approved_claims', []), ensure_ascii=False)}\n"
        f"{memory_block}"
    )
    user_prompt = (
        f"用户需求：{user_request}\n\n"
        f"检索到的资料：\n{json.dumps(evidence, ensure_ascii=False, indent=2)}"
    )
    resp = await llm.complete(
        route=route,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_context={
            "kind": "v1_writer",
            "brand_code": brand_code,
            "brand_name": boundaries["brand_name"],
            "user_request": user_request,
            "evidence": evidence,
        },
    )
    db.record_usage(
        task_id=task_id,
        tenant_id=tenant_id,
        brand_code=brand_code,
        node_name="v1_writer",
        model=resp.model,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        cache_read_tokens=resp.cache_read_tokens,
    )
    draft_content = resp.content
    title = next(
        (ln[2:].strip() for ln in draft_content.splitlines() if ln.startswith("# ")),
        f"{boundaries['brand_name']} 生成稿件",
    )

    # Post-hoc passive audit ONLY for evaluation metrics (v1 does NOT loop to fix violations)
    redline_hits = mcp_client.access.check_redlines(draft_content)
    passive_review = {
        "passed": len(redline_hits) == 0,
        "score": max(40.0, 92.0 - 25.0 * len(redline_hits)),
        "redline_violations": redline_hits,
        "unsupported_claims": [],
        "revision_instructions": [],
        "summary": "v1 基线未启用独立 Fact-Checker 审校闭环。",
    }

    saved = db.save_draft(
        task_id=task_id,
        tenant_id=tenant_id,
        brand_code=brand_code,
        title=title,
        content=draft_content,
        review_score=passive_review["score"],
        review_passed=passive_review["passed"],
        evidence=evidence,
        review=passive_review,
    )
    db.add_message(task_id=task_id, role="assistant", content=draft_content, metadata={"draft_id": saved["id"]})
    db.update_task(task_id, status="completed", title=title, review=passive_review)
    usage = db.get_task_usage(task_id)

    await _emit(
        on_event,
        "node_end",
        {"node": "v1_writer", "draft_id": saved["id"], "review": passive_review, "usage": usage},
    )
    return {
        "task_id": task_id,
        "mode": "v1",
        "draft_content": draft_content,
        "saved_draft": saved,
        "evidence": evidence,
        "review_report": passive_review,
        "usage_summary": usage,
    }
