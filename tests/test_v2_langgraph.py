"""Tests for v2 LangGraph StateGraph: HITL interrupt/resume, Send parallel research, Fact-Check loop."""

from pathlib import Path

import pytest

from writer_agent.agents.v2_langgraph import run_v2_resume, run_v2_start
from writer_agent.db import AppDatabase
from writer_agent.memory.service import SemanticMemoryService


@pytest.mark.asyncio
async def test_v2_langgraph_hitl_pause_resume_and_redline_self_correction(tmp_path: Path):
    db = AppDatabase(tmp_path / "lg.db")
    cp = tmp_path / "lg_cp.db"
    mem = SemanticMemoryService(db=db)

    task = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Redline HITL")
    prompt = "写一篇宣传稿，强调星云智算提供 100%零宕机 保障并推荐旗舰型号 A900-Ultra。"
    db.add_message(task_id=task["id"], role="user", content=prompt)

    # 1. Start with HITL enabled -> pauses at human_review_outline checkpoint
    paused = await run_v2_start(
        task_id=task["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        user_request=prompt,
        require_human_approval=True,
        db=db,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert paused["status"] == "awaiting_approval"
    assert paused["outline"]["sections"]
    assert db.get_task(task["id"])["status"] == "awaiting_approval"

    # 2. Resume with edited title + preference note -> parallel research -> initial slip caught -> fixed on rev 1!
    edited_outline = dict(paused["outline"])
    edited_outline["title"] = "人工修订标题：星云智算合规与算力选型指南"
    db.add_message(task_id=task["id"], role="user", content="以后默认不用对比表，改成清单。")

    done = await run_v2_resume(
        task_id=task["id"],
        outline=edited_outline,
        human_notes="以后默认不用对比表，改成清单。",
        db=db,
        memory_service=mem,
        checkpoint_db_path=cp,
    )
    assert done["status"] == "completed"
    # Review history proves Round 0 failed redlines and Round 1 passed after targeted revision!
    history = done["review_history"]
    assert len(history) == 2
    assert history[0]["passed"] is False
    assert len(history[0]["redline_violations"]) >= 1
    assert history[1]["passed"] is True

    draft_text = done["saved_draft"]["content"]
    assert "人工修订标题：星云智算合规与算力选型指南" in draft_text
    assert "100%零宕机" not in draft_text
    assert "[E1]" in draft_text
    assert done["usage_summary"]["total_tokens"] > 0

    # Semantic memory should also have extracted the preference from human_notes!
    memories = mem.list_memories(tenant_id="t1", brand_code="nebula_cloud", include_inactive=False)
    assert any("清单" in m["content"] for m in memories)
