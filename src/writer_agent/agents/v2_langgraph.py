"""v2 Production Multi-Agent Writer powered by LangGraph StateGraph.

Graph Topology:
    START
      -> load_context          (preheat brand boundaries + wiki index + recall semantic memories)
      -> planner               (structured JSON OutlinePlan with per-section research queries)
      -> human_review_outline  (LangGraph `interrupt()` HITL pause when require_human_approval=True)
      -> [Send fan-out] section_researcher  (parallel scoped MCP knowledge retrieval per section)
      -> synthesize_evidence   (deduplicate chunks, assign E1..En citation IDs, aggregate diagnostics)
      -> writer                (generate cited Markdown draft or apply targeted revision instructions)
      -> fact_checker          (independent deterministic redline + LLM evidence verifier)
      -> conditional edge:
            if passed OR revision_count >= max_revisions -> finalize
            else -> writer (targeted self-correction loop)
      -> finalize              (persist versioned draft, compute per-node cost, extract semantic memory)
      -> END
"""

from __future__ import annotations

import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from writer_agent.agents.schemas import (
    AGENT_TOOL_POLICY,
    OutlinePlan,
    ReviewReport,
    SectionResearchInput,
    WriterGraphState,
)
from writer_agent.agents.verifiers import (
    build_writer_prompts,
    is_review_better,
    verify_citations_and_anchors,
)
from writer_agent.config import settings
from writer_agent.db import AppDatabase, default_db
from writer_agent.llm import LLMGateway, default_llm
from writer_agent.mcp_kb.dedup import ToolCallDedupCache
from writer_agent.mcp_kb.server import get_default_kb_store, make_tool_client
from writer_agent.mcp_kb.store import KnowledgeBaseStore
from writer_agent.memory.service import SemanticMemoryService, default_memory_service
from writer_agent.observability import emit_structured_log, new_span_id, new_trace_id


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("Model did not return valid JSON object")


def build_writer_graph(
    *,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpointer: Any = None,
):
    """Compile the LangGraph multi-agent verifiable writer StateGraph."""
    db = db or default_db
    llm = llm or default_llm
    kb_store = kb_store or get_default_kb_store()
    memory_service = memory_service or default_memory_service
    task_dedup_caches: dict[str, ToolCallDedupCache] = {}

    def _dedup_for(task_id: str) -> ToolCallDedupCache:
        cache = task_dedup_caches.get(task_id)
        if cache is None:
            cache = ToolCallDedupCache()
            task_dedup_caches[task_id] = cache
        return cache

    async def load_context(state: WriterGraphState) -> dict[str, Any]:
        mcp_client = make_tool_client(
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            store=kb_store,
            dedup_cache=_dedup_for(state["task_id"]),
        )
        boundaries = mcp_client.call_tool("get_brand_boundaries")
        wiki_res = mcp_client.call_tool("list_wiki_pages")
        memory_block, active_memories, memory_trace = memory_service.recall_block(
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            query=state["user_request"],
            return_trace=True,
        )
        return {
            "brand_name": boundaries["brand_name"],
            "boundaries": boundaries,
            "wiki_index": wiki_res.get("pages", []),
            "memory_block": memory_block,
            "core_memory_block": memory_trace.get("core_block", ""),
            "archival_memory_block": memory_trace.get("archival_block", ""),
            "active_memories": active_memories,
            "revision_count": 0,
            "review_history": [],
            "gap_research_count": 0,
            "memory_recall_trace": memory_trace,
        }

    async def planner(state: WriterGraphState) -> dict[str, Any]:
        route = settings.resolve_route("planner")
        system_prompt = (
            "你是资深企业内容架构师（Planner Agent）。\n"
            "请根据品牌边界、Wiki 目录、用户长期记忆和本轮写作要求，输出严格 JSON 格式的写作大纲。\n"
            "请严格控制在 3~4 个核心章节（不超过 4 个 section），每个 section 包含 id, heading, objective, research_query, wiki_slug（可选）。\n"
            "注意：严禁在大纲中承诺品牌红线禁止的表述。"
        )
        user_prompt = (
            f"品牌：{state['brand_name']} ({state['brand_code']})\n"
            f"用户需求：{state['user_request']}\n"
            f"Wiki 目录：{json.dumps(state.get('wiki_index', []), ensure_ascii=False)}\n"
            f"合规红线：{json.dumps(state.get('boundaries', {}).get('redlines', []), ensure_ascii=False)}\n"
            f"{state.get('memory_block', '')}"
        )
        parsed_model, resp = await llm.complete_structured(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=OutlinePlan,
            mock_context={
                "kind": "planner",
                "brand_code": state["brand_code"],
                "brand_name": state["brand_name"],
                "user_request": state["user_request"],
                "memories": [m["content"] for m in state.get("active_memories", [])],
            },
        )
        db.record_usage(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            node_name="planner",
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_read_tokens=resp.cache_read_tokens,
        )
        parsed = parsed_model.model_dump()
        db.update_task(state["task_id"], title=parsed["title"], outline=parsed)
        return {"outline": parsed}

    async def human_review_outline(state: WriterGraphState) -> dict[str, Any]:
        if not state.get("require_human_approval", False):
            return {"human_notes": ""}

        db.update_task(state["task_id"], status="awaiting_approval", outline=state["outline"])
        decision = interrupt(
            {
                "type": "outline_approval",
                "task_id": state["task_id"],
                "outline": state["outline"],
                "message": "大纲已规划完成，请确认或调整后继续并行取证与成稿。",
            }
        )
        db.update_task(state["task_id"], status="running")
        if isinstance(decision, dict):
            updated_outline = decision.get("outline") or state["outline"]
            validated = OutlinePlan.model_validate(updated_outline).model_dump()
            notes = str(decision.get("human_notes") or "").strip()
            db.update_task(state["task_id"], title=validated["title"], outline=validated)
            return {"outline": validated, "human_notes": notes}
        return {"human_notes": ""}

    def fan_out_research(state: WriterGraphState) -> list[Send]:
        sections = state.get("outline", {}).get("sections", [])[:5]
        if not sections:
            sections = [
                {
                    "id": "sec1",
                    "heading": "核心内容",
                    "objective": state["user_request"],
                    "research_query": state["user_request"],
                    "wiki_slug": None,
                }
            ]
        return [
            Send(
                "section_researcher",
                SectionResearchInput(
                    task_id=state["task_id"],
                    trace_id=state.get("trace_id", ""),
                    root_span_id=state.get("root_span_id", ""),
                    tenant_id=state["tenant_id"],
                    brand_code=state["brand_code"],
                    section=sec,
                ),
            )
            for sec in sections
        ]

    async def section_researcher(sub_state: SectionResearchInput) -> dict[str, Any]:
        """Parallel worker executing strictly scoped MCP tools for a single outline section."""
        sec = sub_state["section"]
        mcp_client = make_tool_client(
            tenant_id=sub_state["tenant_id"],
            brand_code=sub_state["brand_code"],
            allowed_tools=set(AGENT_TOOL_POLICY["section_researcher"]),
            store=kb_store,
            dedup_cache=_dedup_for(sub_state["task_id"]),
        )
        collected: list[dict[str, Any]] = []
        diags: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        try:
            wiki_slug = sec.get("wiki_slug")
            if wiki_slug:
                wiki_doc = mcp_client.call_tool("read_wiki_page", {"slug": wiki_slug})
                if "error" not in wiki_doc:
                    collected.append(
                        {
                            "section_id": sec["id"],
                            "chunk_id": f"{sub_state['brand_code']}:wiki:{wiki_slug}",
                            "title": wiki_doc["title"],
                            "content": wiki_doc["content"],
                            "exact_ids": wiki_doc.get("exact_ids", []),
                            "near_miss_warnings": [],
                        }
                    )

            search_res = mcp_client.call_tool(
                "search_brand_facts",
                {"query": sec.get("research_query") or sec.get("heading", ""), "top_k": 3},
            )
            diag = search_res.get("diagnostics", {})
            diags.append({"section_id": sec["id"], **diag})
            for hit in search_res.get("hits", []):
                collected.append(
                    {
                        "section_id": sec["id"],
                        "chunk_id": hit["chunk_id"],
                        "title": hit["title"],
                        "content": hit["content"],
                        "exact_ids": hit.get("exact_id_hits", []),
                        "near_miss_warnings": diag.get("near_miss_warnings", []),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            errors.append({"section_id": sec["id"], "error": str(exc)})
        return {"raw_evidence": collected, "retrieval_diagnostics": diags, "research_errors": errors}

    async def synthesize_evidence(state: WriterGraphState) -> dict[str, Any]:
        """Deduplicate parallel research results with bounded context budget and deterministic E1..En IDs."""
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        max_chunks = 12
        max_chunk_chars = 1200
        for item in sorted(state.get("raw_evidence", []), key=lambda item: (item.get("section_id", ""), item.get("chunk_id", ""))):
            cid = item["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            bounded_item = dict(item)
            content = str(bounded_item.get("content", ""))
            if len(content) > max_chunk_chars:
                bounded_item["content"] = content[:max_chunk_chars] + "…(已截断)"
            deduped.append(
                {
                    "evidence_id": f"E{len(deduped) + 1}",
                    **bounded_item,
                }
            )
            if len(deduped) >= max_chunks:
                break
        return {"evidence": deduped}

    async def writer(state: WriterGraphState) -> dict[str, Any]:
        route = settings.resolve_route("writer")
        rev = int(state.get("revision_count", 0))
        review_feedback = state.get("review_report") if rev > 0 else None

        system_prompt, user_prompt, prefix_hash = build_writer_prompts(
            brand_name=state["brand_name"],
            boundaries=state.get("boundaries", {}),
            core_memory_block=state.get("core_memory_block", ""),
            archival_memory_block=state.get("archival_memory_block", ""),
            user_request=state["user_request"],
            human_notes=state.get("human_notes", ""),
            outline=state.get("outline", {}),
            evidence=state.get("evidence", []),
            revision_count=rev,
            review_feedback=review_feedback,
            previous_draft=state.get("draft_content", ""),
        )
        resp = await llm.complete(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            mock_context={
                "kind": "writer",
                "brand_code": state["brand_code"],
                "brand_name": state["brand_name"],
                "user_request": state["user_request"],
                "outline": state.get("outline", {}),
                "evidence": state.get("evidence", []),
                "memories": [m["content"] for m in state.get("active_memories", [])],
                "revision_count": rev,
                "review_feedback": review_feedback,
            },
        )
        db.record_usage(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            node_name=f"writer_r{rev}" if rev > 0 else "writer",
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_read_tokens=resp.cache_read_tokens,
        )
        return {"draft_content": resp.content, "static_prefix_hash": prefix_hash}

    async def gap_researcher(state: WriterGraphState) -> dict[str, Any]:
        queries = list(state.get("review_report", {}).get("missing_evidence_queries", []))
        client = make_tool_client(
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            allowed_tools=set(AGENT_TOOL_POLICY["gap_researcher"]),
            store=kb_store,
            dedup_cache=_dedup_for(state["task_id"]),
        )
        evidence: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for query in queries:
            try:
                result = client.call_tool("search_brand_facts", {"query": query, "top_k": 3})
                diag = result.get("diagnostics", {})
                diagnostics.append({"query": query, **diag})
                for hit in result.get("hits", []):
                    evidence.append(
                        {
                            "section_id": "gap_research",
                            "chunk_id": hit["chunk_id"],
                            "title": hit["title"],
                            "content": hit["content"],
                            "exact_ids": hit.get("exact_id_hits", []),
                            "near_miss_warnings": diag.get("near_miss_warnings", []),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append({"section_id": "gap_research", "query": query, "error": str(exc)})
        return {
            "raw_evidence": evidence,
            "retrieval_diagnostics": diagnostics,
            "research_errors": errors,
            "gap_research_count": int(state.get("gap_research_count", 0)) + 1,
        }

    async def fact_checker(state: WriterGraphState) -> dict[str, Any]:
        """Independent Reviewer & Redline Guard combining deterministic regex + LLM audit."""
        mcp_client = make_tool_client(
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            allowed_tools=set(AGENT_TOOL_POLICY["fact_checker"]),
            store=kb_store,
        )
        draft = state.get("draft_content", "")
        deterministic_redlines = mcp_client.call_tool("check_redlines", {"draft": draft})

        route = settings.resolve_route("reviewer")
        system_prompt = (
            "你是独立的事实核验与品牌合规审校 Agent（Fact-Checker & Redline Reviewer）。\n"
            "请严格对照【品牌红线】与【证据清单】审查待审核草稿，输出严格 JSON：\n"
            '{"passed": true/false, "score": 0-100, "citation_count": int, '
            '"redline_violations": [...], "unsupported_claims": [...], '
            '"revision_instructions": [...], "summary": "..."}'
        )
        user_prompt = (
            f"边界：{json.dumps(state.get('boundaries', {}), ensure_ascii=False)}\n"
            f"确定性红线命中：{json.dumps(deterministic_redlines, ensure_ascii=False)}\n"
            f"证据清单：{json.dumps(state.get('evidence', []), ensure_ascii=False)}\n\n"
            f"目标字数：{state.get('outline', {}).get('target_words', 1200)}\n"
            f"待审草稿：\n{draft}"
        )
        validated_model, resp = await llm.complete_structured(
            route=route,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=ReviewReport,
            mock_context={
                "kind": "reviewer",
                "brand_code": state["brand_code"],
                "draft": draft,
                "evidence": state.get("evidence", []),
                "deterministic_redlines": deterministic_redlines,
            },
        )
        rev = int(state.get("revision_count", 0))
        db.record_usage(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            node_name=f"fact_checker_r{rev}" if rev > 0 else "fact_checker",
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_read_tokens=resp.cache_read_tokens,
        )

        report_dict = validated_model.model_dump()
        # Hard invariant #1: deterministic redline hits ALWAYS force passed=False even if an LLM overlooks them
        if deterministic_redlines:
            report_dict["passed"] = False
            report_dict["redline_violations"] = deterministic_redlines
            for rl in deterministic_redlines:
                msg = f"删除违规表述「{rl['matched_text']}」：{rl['reason']}"
                if msg not in report_dict.get("revision_instructions", []):
                    report_dict.setdefault("revision_instructions", []).append(msg)

        # Hard invariant #2 (Anti-False-Completion): deterministically verify inline `[E#]` citation anchors
        citation_check = verify_citations_and_anchors(draft, state.get("evidence", []))
        report_dict["citation_verification"] = citation_check
        report_dict["citation_count"] = int(citation_check.get("total_mentions", 0))
        if not citation_check["passed"]:
            report_dict["passed"] = False
            for issue in citation_check["issues"]:
                if issue not in report_dict.get("unsupported_claims", []):
                    report_dict.setdefault("unsupported_claims", []).append(issue)
                if issue not in report_dict.get("revision_instructions", []):
                    report_dict.setdefault("revision_instructions", []).append(issue)

        validated = ReviewReport.model_validate(report_dict).model_dump()
        history = list(state.get("review_history", []))
        history.append({"round": rev, **validated})
        next_rev = rev if validated["passed"] else rev + 1
        max_revs = int(state.get("max_revisions", settings.max_revisions))

        # Track Best-Draft snapshot across rounds so circuit breakers can roll back regressions
        best_draft = state.get("best_draft_content", "")
        best_review = state.get("best_review_report")
        best_round = int(state.get("best_draft_round", rev))
        if not best_draft or is_review_better(validated, best_review):
            best_draft = draft
            best_review = dict(validated)
            best_round = rev

        # Compute routing decision & termination_reason INSIDE the node so LangGraph
        # persists them reliably in checkpointed state (edge routers must stay pure).
        termination_reason = ""
        if validated["passed"]:
            termination_reason = "passed"
        elif len(history) >= 2:
            latest, previous = history[-1], history[-2]
            latest_issues = len(latest.get("redline_violations", [])) + len(latest.get("unsupported_claims", []))
            previous_issues = len(previous.get("redline_violations", [])) + len(previous.get("unsupported_claims", []))
            if latest.get("score", 0) <= previous.get("score", 0) and latest_issues >= previous_issues:
                termination_reason = "stagnation_detected"

        if not termination_reason and not validated["passed"]:
            usage = db.get_task_usage(state["task_id"])
            if float(usage.get("cost_cny", 0)) >= float(state.get("max_cost_cny", 2.0)):
                termination_reason = "budget_exceeded"
            elif validated.get("missing_evidence_queries") and int(state.get("gap_research_count", 0)) < 1:
                termination_reason = ""  # will route to gap_researcher
            elif next_rev > max_revs:
                termination_reason = "max_revisions"

        validated["termination_reason"] = termination_reason
        history[-1]["termination_reason"] = termination_reason

        return {
            "review_report": validated,
            "review_history": history,
            "revision_count": next_rev,
            "termination_reason": termination_reason,
            "best_draft_content": best_draft,
            "best_review_report": best_review,
            "best_draft_round": best_round,
        }

    def route_after_review(state: WriterGraphState) -> str:
        """Pure conditional edge router reading persisted decision fields from state."""
        report = state.get("review_report", {})
        reason = state.get("termination_reason") or report.get("termination_reason", "")
        if reason in {"passed", "stagnation_detected", "budget_exceeded", "max_revisions"}:
            db.record_trace(
                task_id=state["task_id"],
                trace_id=state.get("trace_id", ""),
                span_id=new_span_id(),
                parent_span_id=state.get("root_span_id", ""),
                node_name="route_after_review",
                agent_role="router",
                status="completed",
                latency_ms=0,
                route_decision=reason,
            )
            return "finalize"
        if report.get("missing_evidence_queries") and int(state.get("gap_research_count", 0)) < 1:
            db.record_trace(
                task_id=state["task_id"],
                trace_id=state.get("trace_id", ""),
                span_id=new_span_id(),
                parent_span_id=state.get("root_span_id", ""),
                node_name="route_after_review",
                agent_role="router",
                status="completed",
                latency_ms=0,
                route_decision="gap_research",
            )
            return "gap_researcher"
        db.record_trace(
            task_id=state["task_id"],
            trace_id=state.get("trace_id", ""),
            span_id=new_span_id(),
            parent_span_id=state.get("root_span_id", ""),
            node_name="route_after_review",
            agent_role="router",
            status="completed",
            latency_ms=0,
            route_decision="revise",
        )
        return "writer"

    async def finalize(state: WriterGraphState) -> dict[str, Any]:
        draft_content = state.get("draft_content", "")
        review = dict(state.get("review_report", {}))
        term_reason = state.get("termination_reason") or review.get("termination_reason", "")
        review["termination_reason"] = term_reason

        # Best-Draft Rollback Guard: if circuit breaker / max_revisions halted after a regression,
        # automatically roll back to the highest-scoring historical draft snapshot.
        best_draft = state.get("best_draft_content", "")
        best_review = state.get("best_review_report")
        if (
            not review.get("passed")
            and best_draft
            and best_review
            and is_review_better(best_review, review)
        ):
            draft_content = best_draft
            rolled_review = dict(best_review)
            rolled_review["termination_reason"] = term_reason
            rolled_review["rolled_back_to_best"] = True
            rolled_review["best_round"] = state.get("best_draft_round")
            review = rolled_review

        title = state.get("outline", {}).get("title") or next(
            (ln[2:].strip() for ln in draft_content.splitlines() if ln.startswith("# ")),
            f"{state['brand_name']} 成稿",
        )
        evidence = state.get("evidence", [])
        dedup_stats = _dedup_for(state["task_id"]).stats()

        saved = db.save_draft(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
            title=title,
            content=draft_content,
            review_score=float(review.get("score", 0.0)),
            review_passed=bool(review.get("passed", False)),
            evidence=evidence,
            review=review,
        )
        db.add_message(
            task_id=state["task_id"],
            role="assistant",
            content=draft_content,
            metadata={"draft_id": saved["id"], "review": review},
        )
        mem_res = await memory_service.extract_from_task(
            task_id=state["task_id"],
            tenant_id=state["tenant_id"],
            brand_code=state["brand_code"],
        )
        usage = db.get_task_usage(state["task_id"])
        db.update_task(state["task_id"], status="completed", title=title, review=review)
        task_dedup_caches.pop(state["task_id"], None)
        return {
            "draft_content": draft_content,
            "review_report": review,
            "saved_draft": saved,
            "memory_extract_result": mem_res,
            "usage_summary": usage,
            "tool_dedup_stats": dedup_stats,
        }

    def traced_node(node_name: str, agent_role: str, node_fn: Any):
        async def wrapped(node_state: Any) -> dict[str, Any]:
            started = time.perf_counter()
            is_dict = isinstance(node_state, dict)
            task_id = node_state.get("task_id", "") if is_dict else ""
            trace_id = node_state.get("trace_id", "") if is_dict else ""
            parent_span_id = node_state.get("root_span_id", "") if is_dict else ""
            tenant_id = node_state.get("tenant_id", "") if is_dict else ""
            brand_code = node_state.get("brand_code", "") if is_dict else ""
            span_id = new_span_id()
            status = "completed"
            error_type = ""
            error_message = ""
            output: dict[str, Any] = {}
            try:
                output = await node_fn(node_state)
                return output
            except Exception as exc:
                is_interrupt = type(exc).__name__ == "GraphInterrupt"
                status = "paused_hitl" if is_interrupt else "failed"
                if not is_interrupt:
                    error_type = type(exc).__name__
                    error_message = str(exc)[:400]
                raise
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000
                db.record_trace(
                    task_id=task_id,
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    node_name=node_name,
                    agent_role=agent_role,
                    status=status,
                    latency_ms=elapsed_ms,
                    error_type=error_type,
                    error_message=error_message,
                    input_summary=json.dumps({k: node_state.get(k) for k in ("revision_count", "gap_research_count") if is_dict and k in node_state}, ensure_ascii=False),
                    output_summary=json.dumps({k: output.get(k) for k in ("review_report", "termination_reason", "research_errors") if k in output}, ensure_ascii=False),
                )
                emit_structured_log(
                    "node_span",
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    task_id=task_id,
                    tenant_id=tenant_id,
                    brand_code=brand_code,
                    node_name=node_name,
                    status=status,
                    latency_ms=elapsed_ms,
                    extra={"agent_role": agent_role, "error_type": error_type} if error_type else {"agent_role": agent_role},
                )

        return wrapped

    builder = StateGraph(WriterGraphState)
    builder.add_node("load_context", traced_node("load_context", "context", load_context))
    builder.add_node("planner", traced_node("planner", "planner", planner))
    builder.add_node("human_review_outline", traced_node("human_review_outline", "planner", human_review_outline))
    builder.add_node("section_researcher", traced_node("section_researcher", "section_researcher", section_researcher))
    builder.add_node("gap_researcher", traced_node("gap_researcher", "gap_researcher", gap_researcher))
    builder.add_node("synthesize_evidence", traced_node("synthesize_evidence", "research", synthesize_evidence))
    builder.add_node("writer", traced_node("writer", "writer", writer))
    builder.add_node("fact_checker", traced_node("fact_checker", "fact_checker", fact_checker))
    builder.add_node("finalize", traced_node("finalize", "finalize", finalize))

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "planner")
    builder.add_edge("planner", "human_review_outline")
    builder.add_conditional_edges("human_review_outline", fan_out_research, ["section_researcher"])
    builder.add_edge("section_researcher", "synthesize_evidence")
    builder.add_edge("synthesize_evidence", "writer")
    builder.add_edge("writer", "fact_checker")
    builder.add_conditional_edges(
        "fact_checker",
        route_after_review,
        {"writer": "writer", "gap_researcher": "gap_researcher", "finalize": "finalize"},
    )
    builder.add_edge("gap_researcher", "synthesize_evidence")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


@asynccontextmanager
async def open_writer_graph(
    *,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpoint_db_path: Path | None = None,
) -> AsyncIterator[Any]:
    """Open compiled LangGraph with persistent AsyncSqliteSaver checkpointing."""
    cp_path = checkpoint_db_path or settings.checkpoint_db_path
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(cp_path)) as saver:
        graph = build_writer_graph(
            db=db,
            llm=llm,
            kb_store=kb_store,
            memory_service=memory_service,
            checkpointer=saver,
        )
        yield graph


async def run_v2_start(
    *,
    task_id: str,
    tenant_id: str,
    brand_code: str,
    user_request: str,
    require_human_approval: bool = True,
    max_revisions: int | None = None,
    max_cost_cny: float = 2.0,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpoint_db_path: Path | None = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Start a v2 LangGraph run (pauses at HITL interrupt when require_human_approval=True)."""
    config = {"configurable": {"thread_id": task_id}}
    trace_id = new_trace_id()
    root_span_id = new_span_id()
    initial_state: WriterGraphState = {
        "task_id": task_id,
        "trace_id": trace_id,
        "root_span_id": root_span_id,
        "tenant_id": tenant_id,
        "brand_code": brand_code,
        "user_request": user_request,
        "require_human_approval": require_human_approval,
        "max_revisions": settings.max_revisions if max_revisions is None else max_revisions,
        "max_cost_cny": max_cost_cny,
        "gap_research_count": 0,
        "raw_evidence": [],
        "retrieval_diagnostics": [],
        "research_errors": [],
    }
    return await _stream_graph(
        input_or_cmd=initial_state,
        config=config,
        db=db,
        llm=llm,
        kb_store=kb_store,
        memory_service=memory_service,
        checkpoint_db_path=checkpoint_db_path,
        on_event=on_event,
    )


async def run_v2_resume(
    *,
    task_id: str,
    outline: dict[str, Any] | None = None,
    human_notes: str = "",
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpoint_db_path: Path | None = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Resume a checkpointed v2 LangGraph run after Human-in-the-Loop outline approval."""
    config = {"configurable": {"thread_id": task_id}}
    resume_payload = {"approved": True, "outline": outline, "human_notes": human_notes}
    return await _stream_graph(
        input_or_cmd=Command(resume=resume_payload),
        config=config,
        db=db,
        llm=llm,
        kb_store=kb_store,
        memory_service=memory_service,
        checkpoint_db_path=checkpoint_db_path,
        on_event=on_event,
    )


async def run_v2_recover(
    *,
    task_id: str,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpoint_db_path: Path | None = None,
    on_event: Any = None,
) -> dict[str, Any]:
    """Recover a crashed/interrupted v2 LangGraph run directly from its last persisted checkpoint.

    Passes `input=None` to LangGraph so already-completed upstream supersteps (e.g. `load_context`,
    `planner`, `section_researcher`) are NOT re-executed, resuming strictly from pending nodes.
    """
    db = db or default_db
    config = {"configurable": {"thread_id": task_id}}
    async with open_writer_graph(
        db=db,
        llm=llm,
        kb_store=kb_store,
        memory_service=memory_service,
        checkpoint_db_path=checkpoint_db_path,
    ) as graph:
        snapshot = await graph.aget_state(config)
        if not snapshot or not snapshot.values:
            raise ValueError(f"No persisted checkpoint found for task '{task_id}'")
        pending_nodes = list(snapshot.next or ())
        if not pending_nodes:
            raise ValueError(f"Task '{task_id}' has no pending checkpoint nodes to recover")
        trace_id = str(snapshot.values.get("trace_id") or new_trace_id())
        root_span_id = str(snapshot.values.get("root_span_id") or "")

    db.update_task(task_id, status="running", error_message="")
    rec_span = new_span_id()
    db.record_trace(
        task_id=task_id,
        trace_id=trace_id,
        span_id=rec_span,
        parent_span_id=root_span_id,
        node_name="checkpoint_recovery",
        agent_role="runtime",
        status="completed",
        latency_ms=0.0,
        route_decision="checkpoint_recovered",
        output_summary=json.dumps({"resumed_nodes": pending_nodes}, ensure_ascii=False),
    )
    emit_structured_log(
        "checkpoint_recovery_start",
        trace_id=trace_id,
        span_id=rec_span,
        parent_span_id=root_span_id,
        task_id=task_id,
        node_name="checkpoint_recovery",
        status="started",
        extra={"resumed_nodes": pending_nodes},
    )

    result = await _stream_graph(
        input_or_cmd=None,
        config=config,
        db=db,
        llm=llm,
        kb_store=kb_store,
        memory_service=memory_service,
        checkpoint_db_path=checkpoint_db_path,
        on_event=on_event,
    )
    result["recovered_from_checkpoint"] = True
    result["resumed_nodes"] = pending_nodes
    return result


async def _stream_graph(
    *,
    input_or_cmd: Any,
    config: dict[str, Any],
    db: AppDatabase | None,
    llm: LLMGateway | None,
    kb_store: KnowledgeBaseStore | None,
    memory_service: SemanticMemoryService | None,
    checkpoint_db_path: Path | None,
    on_event: Any,
) -> dict[str, Any]:
    db = db or default_db
    async with open_writer_graph(
        db=db,
        llm=llm,
        kb_store=kb_store,
        memory_service=memory_service,
        checkpoint_db_path=checkpoint_db_path,
    ) as graph:
        interrupted_payload = None
        async for chunk in graph.astream(input_or_cmd, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                intr = chunk["__interrupt__"]
                val = intr[0].value if isinstance(intr, (list, tuple)) and intr else intr
                interrupted_payload = val
                if on_event is not None:
                    await on_event("hitl_interrupt", val if isinstance(val, dict) else {"value": val})
                continue
            for node_name, node_output in chunk.items():
                if on_event is not None:
                    summary = _summarize_node_event(node_name, node_output)
                    await on_event("node_update", {"node": node_name, "summary": summary})

        snapshot = await graph.aget_state(config)
        values = dict(snapshot.values)
        if interrupted_payload is not None or snapshot.next:
            return {
                "status": "awaiting_approval",
                "interrupt": interrupted_payload,
                "outline": values.get("outline"),
                "state": values,
            }
        return {
            "status": "completed",
            "state": values,
            "saved_draft": values.get("saved_draft"),
            "review_report": values.get("review_report"),
            "review_history": values.get("review_history", []),
            "evidence": values.get("evidence", []),
            "memory_extract_result": values.get("memory_extract_result"),
            "usage_summary": values.get("usage_summary"),
            "termination_reason": values.get("termination_reason") or (values.get("review_report") or {}).get("termination_reason", ""),
            "traces": db.list_traces(values.get("task_id", config["configurable"]["thread_id"])),
        }


def _summarize_node_event(node_name: str, output: Any) -> dict[str, Any]:
    if not isinstance(output, dict):
        return {}
    if node_name == "load_context":
        return {
            "brand_name": output.get("brand_name"),
            "wiki_pages": len(output.get("wiki_index", [])),
            "recalled_memories": len(output.get("active_memories", [])),
        }
    if node_name == "planner":
        outline = output.get("outline", {})
        return {
            "title": outline.get("title"),
            "section_count": len(outline.get("sections", [])),
            "outline": outline,
        }
    if node_name == "section_researcher":
        return {"chunks_found": len(output.get("raw_evidence", []))}
    if node_name == "synthesize_evidence":
        return {
            "evidence_count": len(output.get("evidence", [])),
            "evidence": output.get("evidence", []),
        }
    if node_name == "writer":
        content = output.get("draft_content", "")
        return {"chars": len("".join(content.split())), "preview": content[:240]}
    if node_name == "fact_checker":
        return {"review": output.get("review_report", {})}
    if node_name == "finalize":
        return {
            "draft_id": (output.get("saved_draft") or {}).get("id"),
            "usage": output.get("usage_summary"),
            "memory_extract": output.get("memory_extract_result"),
        }
    return {}
