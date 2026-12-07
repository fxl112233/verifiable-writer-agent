"""Tests for Semantic Long-Term Memory (ADD/UPDATE/INVALIDATE, isolation, tombstones)."""

from pathlib import Path

import pytest

from writer_agent.db import AppDatabase
from writer_agent.memory.service import SemanticMemoryService, looks_one_off


@pytest.mark.asyncio
async def test_semantic_memory_add_update_supersede_and_invalidate(tmp_path: Path):
    db = AppDatabase(tmp_path / "mem.db")
    svc = SemanticMemoryService(db=db)

    # 1. Initial task adds table preference + FAQ preference
    t1 = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Task 1")
    db.add_message(task_id=t1["id"], role="user", content="以后都用对比表展示机型参数，并且以后每次都加FAQ。")
    res1 = await svc.extract_from_task(task_id=t1["id"], tenant_id="t1", brand_code="nebula_cloud")
    assert res1["added"] == 2

    active_before = svc.list_memories(tenant_id="t1", brand_code="nebula_cloud", include_inactive=False)
    assert len(active_before) == 2

    # 2. Second task expresses conflicting preference -> UPDATE supersedes table memory & INVALIDATE retires FAQ
    t2 = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Task 2")
    db.add_message(task_id=t2["id"], role="user", content="以后不要对比表了，改成清单；另外以后别写FAQ了。")
    res2 = await svc.extract_from_task(task_id=t2["id"], tenant_id="t1", brand_code="nebula_cloud")
    assert res2["updated"] == 1
    assert res2["invalidated"] == 1

    active_after = svc.list_memories(tenant_id="t1", brand_code="nebula_cloud", include_inactive=False)
    assert len(active_after) == 1
    assert "清单" in active_after[0]["content"]

    all_rows = svc.list_memories(tenant_id="t1", brand_code="nebula_cloud", include_inactive=True)
    superseded = [m for m in all_rows if m["status"] == "superseded"]
    assert len(superseded) == 2


@pytest.mark.asyncio
async def test_memory_respects_operator_delete_and_soft_delete_rename(tmp_path: Path):
    db = AppDatabase(tmp_path / "mem2.db")
    svc = SemanticMemoryService(db=db)

    m1 = svc.add_memory(tenant_id="t1", brand_code="luma_brew", content="保持专业克制的客观口吻，避免夸张营销词汇", source="manual")
    assert m1 is not None
    assert svc.delete_memory(memory_id=m1["id"], tenant_id="t1", brand_code="luma_brew")

    # Automated LLM extraction must NOT resurrect an operator-deleted memory
    t1 = db.create_task(tenant_id="t1", brand_code="luma_brew", title="T1")
    db.add_message(task_id=t1["id"], role="user", content="语气克制一些，不要太营销。")
    res = await svc.extract_from_task(task_id=t1["id"], tenant_id="t1", brand_code="luma_brew")
    assert res["added"] == 0

    # Editing another memory to match a soft-deleted memory's content succeeds (tombstone key freed)
    m2 = svc.add_memory(tenant_id="t1", brand_code="luma_brew", content="临时草稿偏好", source="manual")
    updated = svc.update_memory(
        memory_id=m2["id"],
        tenant_id="t1",
        brand_code="luma_brew",
        content="保持专业克制的客观口吻，避免夸张营销词汇",
    )
    assert updated is not None
    assert updated["content"] == "保持专业克制的客观口吻，避免夸张营销词汇"


def test_one_off_instruction_filter():
    assert looks_one_off("这篇写 800 字") is True
    assert looks_one_off("先给我 3 个标题") is True
    assert looks_one_off("以后默认写 1500 字左右") is False


@pytest.mark.asyncio
async def test_tiered_core_archival_recall_relevance_and_bitemporal_timeline(tmp_path: Path):
    from writer_agent.memory.service import parse_memory_operations

    # NOOP operations are cleanly ignored
    assert parse_memory_operations('{"operations":[{"action":"NOOP"}]}') == []

    db = AppDatabase(tmp_path / "tiered.db")
    svc = SemanticMemoryService(db=db)

    # Core memory (constraint) is always recalled first
    core_item = svc.add_memory(
        tenant_id="t1",
        brand_code="nebula_cloud",
        category="constraint",
        content="对外统一引用最新 ISO-27001-NC-2026 证书编号",
        source="manual",
    )
    # Two archival memories: one relevant to SLA/合规, one relevant to 价格/选型
    arch_sla = svc.add_memory(
        tenant_id="t1",
        brand_code="nebula_cloud",
        category="writing_preference",
        content="写 SLA 可用性与赔偿梯度时请按分点表格呈现",
        source="manual",
    )
    arch_price = svc.add_memory(
        tenant_id="t1",
        brand_code="nebula_cloud",
        category="structure",
        content="介绍 GPU 机型目录价时先给成本对比清单",
        source="manual",
    )
    assert core_item["memory_tier"] == "core"
    assert arch_sla["memory_tier"] == "archival"
    assert arch_price["memory_tier"] == "archival"

    block, picked, trace = svc.recall_block(
        tenant_id="t1",
        brand_code="nebula_cloud",
        query="请重点写 SLA 可用性与赔偿梯度说明",
        return_trace=True,
    )
    assert "## 核心记忆（Core Memory" in block
    assert "## 场景偏好记忆（Archival Recall" in block
    # Core item is first; relevant archival item ranks ahead of unrelated archival item
    assert picked[0]["id"] == core_item["id"]
    assert picked[1]["id"] == arch_sla["id"]
    assert trace["core_count"] == 1
    assert trace["archival_count"] == 2
    # Feedback loop updated hits and last_recalled_at
    assert picked[0]["hits"] == 2
    assert picked[0]["last_recalled_at"] is not None

    # Bi-temporal timeline records valid_from and valid_until after supersede
    replaced = svc.supersede_memory(
        target_id=arch_price["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        new_content="介绍 GPU 机型目录价时统一用三栏价格表",
        category="structure",
    )
    assert replaced is not None
    timeline = svc.get_memory_timeline(tenant_id="t1", brand_code="nebula_cloud")
    old_entry = next(m for m in timeline if m["id"] == arch_price["id"])
    assert old_entry["status"] == "superseded"
    assert old_entry["superseded_by"] == replaced["id"]
    assert old_entry["valid_from"] is not None
    assert old_entry["valid_until"] is not None

