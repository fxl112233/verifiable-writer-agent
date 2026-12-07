"""Typed Pydantic & TypedDict state schemas for the LangGraph writer pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field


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


class SectionResearchInput(TypedDict):
    task_id: str
    tenant_id: str
    brand_code: str
    section: dict[str, Any]


class WriterGraphState(TypedDict, total=False):
    # Immutable request context
    task_id: str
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
    active_memories: list[dict[str, Any]]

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

    # Final artifacts
    saved_draft: dict[str, Any]
    memory_extract_result: dict[str, Any]
    usage_summary: dict[str, Any]
