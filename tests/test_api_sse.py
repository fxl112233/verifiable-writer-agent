"""End-to-end FastAPI SSE, HITL resume, Memory CRUD, and Eval API tests."""

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from writer_agent.api.app import create_app
from writer_agent.db import AppDatabase


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in raw.strip().split("\n\n"):
        if not frame.strip():
            continue
        ev = "message"
        data = ""
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((ev, json.loads(data)))
    return events


@pytest.mark.asyncio
async def test_api_sse_hitl_and_memory_lifecycle(tmp_path: Path):
    db = AppDatabase(tmp_path / "api.db")
    app = create_app(db=db, checkpoint_db_path=tmp_path / "api_cp.db")
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["ok"] is True

        brands = await client.get("/api/brands")
        assert brands.status_code == 200
        assert len(brands.json()["items"]) == 2

        # Start v2 HITL task over SSE
        start_resp = await client.post(
            "/api/tasks/stream",
            json={
                "tenant_id": "t_api",
                "brand_code": "luma_brew",
                "prompt": "写一篇冷萃选购文，强调燃脂减肥和全国次日达。",
                "mode": "v2",
                "require_human_approval": True,
            },
        )
        assert start_resp.status_code == 200
        start_events = _parse_sse(start_resp.text)
        ev_names = [e[0] for e in start_events]
        assert "task_created" in ev_names
        assert "awaiting_approval" in ev_names

        task_id = dict(start_events)["task_created"]["task"]["id"]
        outline = dict(start_events)["awaiting_approval"]["outline"]

        # Resume over SSE
        resume_resp = await client.post(
            f"/api/tasks/{task_id}/resume/stream",
            json={"tenant_id": "t_api", "outline": outline, "human_notes": ""},
        )
        assert resume_resp.status_code == 200
        resume_events = _parse_sse(resume_resp.text)
        completed = dict(resume_events)["completed"]
        assert completed["review_report"]["passed"] is True
        assert "燃脂减肥" not in completed["saved_draft"]["content"]
        assert "全国次日达" not in completed["saved_draft"]["content"]

        # Memory CRUD
        m_add = await client.post(
            "/api/memories",
            json={
                "tenant_id": "t_api",
                "brand_code": "luma_brew",
                "category": "tone",
                "content": "保持轻松幽默的生活化语气",
            },
        )
        assert m_add.status_code == 200
        mid = m_add.json()["item"]["id"]

        m_list = await client.get("/api/memories", params={"tenant_id": "t_api", "brand_code": "luma_brew"})
        assert len(m_list.json()["items"]) == 1

        m_del = await client.delete(f"/api/memories/{mid}", params={"tenant_id": "t_api", "brand_code": "luma_brew"})
        assert m_del.status_code == 200
