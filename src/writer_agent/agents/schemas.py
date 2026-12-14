"""Typed Pydantic & TypedDict state schemas for the LangGraph writer pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field, field_validator


AGENT_TOOL_POLICY: dict[str, tuple[str, ...]] = {
    "planner": (),
    "section_researcher": ("read_wiki_page", "search_brand_facts"),
    "gap_researcher": ("search_brand_facts",),
    "writer": (),
    "fact_checker": ("check_redlines",),
}


class OutlineSection(BaseModel):
    id: str
    heading: str
    objective: str
    research_query: str
    wiki_slug: str | None = None


class OutlinePlan(BaseModel):
    title: str
    angle: str = ""
    target_words: int = 1200
    sections: list[OutlineSection] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str
    section_id: str
    chunk_id: str
    title: str
    content: str
    exact_ids: list[str] = Field(default_factory=list)
    near_miss_warnings: list[str] = Field(default_factory=list)


def _coerce_str_list(value: Any) -> list[str]:
    """Normalize LLM list items whether emitted as plain strings or rich dicts."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return [str(value)]
    out: list[str] = []
    for item in value:
        if isinstance(item, str):
            txt = item.strip()
            if txt:
                out.append(txt)
        elif isinstance(item, dict):
            parts = []
            for key in ("priority", "section", "claim", "issue", "instruction", "action", "reason", "query", "text", "detail"):
                val = item.get(key)
                if val:
                    parts.append(str(val).strip())
            if parts:
                out.append(" | ".join(parts))
            else:
                out.append(" ".join(f"{k}: {v}" for k, v in item.items() if v))
        elif item is not None:
            out.append(str(item))
    return out


class ReviewReport(BaseModel):
    passed: bool
    score: float
    citation_count: int = 0
    redline_violations: list[dict[str, Any]] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    revision_instructions: list[str] = Field(default_factory=list)
    summary: str = ""
    missing_evidence_queries: list[str] = Field(default_factory=list)
    termination_reason: str = ""
    citation_verification: dict[str, Any] = Field(default_factory=dict)
    rolled_back_to_best: bool = False
    best_round: int | None = None

    @field_validator("unsupported_claims", "revision_instructions", "missing_evidence_queries", mode="before")
    @classmethod
    def _normalize_string_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)

    @field_validator("redline_violations", mode="before")
    @classmethod
    def _normalize_redlines(cls, v: Any) -> list[dict[str, Any]]:
        if not v:
            return []
        if isinstance(v, list):
            out = []
            for item in v:
                if isinstance(item, dict):
                    out.append(item)
                elif isinstance(item, str) and item.strip():
                    out.append({"matched_text": item.strip(), "reason": "LLM redline finding"})
            return out
        return []


class SectionResearchInput(TypedDict, total=False):
    task_id: str
    trace_id: str
    root_span_id: str
    tenant_id: str
    brand_code: str
    section: dict[str, Any]


class WriterGraphState(TypedDict, total=False):
    # Immutable request context
    task_id: str
    trace_id: str
    root_span_id: str
    tenant_id: str
    brand_code: str
    brand_name: str
    user_request: str
    require_human_approval: bool
    max_revisions: int
    max_cost_cny: float
    gap_research_count: int
    termination_reason: str

    # Preheated & recalled context
    boundaries: dict[str, Any]
    wiki_index: list[dict[str, str]]
    memory_block: str
    core_memory_block: str
    archival_memory_block: str
    active_memories: list[dict[str, Any]]
    static_prefix_hash: str

    # Planning & HITL
    outline: dict[str, Any]
    human_notes: str

    # Parallel research fan-in (merged across Send workers)
    raw_evidence: Annotated[list[dict[str, Any]], operator.add]
    evidence: list[dict[str, Any]]
    retrieval_diagnostics: Annotated[list[dict[str, Any]], operator.add]
    research_errors: Annotated[list[dict[str, Any]], operator.add]
    memory_recall_trace: dict[str, Any]

    # Drafting & Fact-Checking loop
    draft_content: str
    revision_count: int
    review_report: dict[str, Any]
    review_history: list[dict[str, Any]]
    best_draft_content: str
    best_review_report: dict[str, Any]
    best_draft_round: int
    tool_dedup_stats: dict[str, Any]

    # Final artifacts
    saved_draft: dict[str, Any]
    memory_extract_result: dict[str, Any]
    usage_summary: dict[str, Any]
