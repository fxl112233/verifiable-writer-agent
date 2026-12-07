"""Tests for Exact-ID Retrieval Guard and server-side brand scope enforcement."""

import pytest

from writer_agent.mcp_kb.retrieval_guard import extract_exact_ids
from writer_agent.mcp_kb.store import KnowledgeBaseStore, ScopedKnowledgeAccess


def test_extract_exact_ids_handles_certificates_skus_and_sla():
    text = "有效编号 ISO-27001-NC-2026、SOC2-T2-2026-8841、SLA-99.95% 以及 SC10631011500921 和 NC-H20-8X。"
    ids = extract_exact_ids(text)
    assert "ISO-27001-NC-2026" in ids
    assert "SOC2-T2-2026-8841" in ids
    assert "SLA-99.95%" in ids
    assert "SC10631011500921" in ids
    assert "NC-H20-8X" in ids


def test_retrieval_guard_boosts_exact_id_and_warns_near_miss():
    store = KnowledgeBaseStore()
    access = ScopedKnowledgeAccess(store, tenant_id="t1", bound_brand_code="nebula_cloud")

    # Requesting the valid 2026 certificate returns compliance chunk first and flags sibling 2023 ID
    res = access.search_brand_facts("请核对 ISO-27001-NC-2026 证书有效期", top_k=3)
    assert res["hits"], "Expected compliance chunk hit"
    top = res["hits"][0]
    assert "ISO-27001-NC-2026" in top["exact_id_hits"]
    assert res["diagnostics"]["matched_exact_ids"] == ["ISO-27001-NC-2026"]
    assert any("ISO-27001-NC-2023" in w for w in res["diagnostics"]["near_miss_warnings"])


def test_scope_guard_blocks_cross_brand_override():
    store = KnowledgeBaseStore()
    access = ScopedKnowledgeAccess(
        store,
        tenant_id="t1",
        bound_brand_code="nebula_cloud",
        allowed_brands={"nebula_cloud"},
    )
    with pytest.raises(PermissionError, match="Scope guard blocked cross-brand override"):
        access.search_brand_facts("冷萃黑咖价格", requested_brand="luma_brew")

    with pytest.raises(PermissionError, match="not authorized"):
        ScopedKnowledgeAccess(
            store,
            tenant_id="t1",
            bound_brand_code="luma_brew",
            allowed_brands={"nebula_cloud"},
        )
