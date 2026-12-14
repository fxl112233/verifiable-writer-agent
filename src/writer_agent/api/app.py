"""FastAPI application with SSE streaming, HITL resume, Memory CRUD, and Eval endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from writer_agent.agents.v1_react import run_v1_baseline
from writer_agent.agents.v2_langgraph import run_v2_recover, run_v2_resume, run_v2_start
from writer_agent.config import PROJECT_ROOT, settings
from writer_agent.db import AppDatabase, default_db
from writer_agent.llm import LLMGateway, default_llm
from writer_agent.mcp_kb.server import get_default_kb_store
from writer_agent.mcp_kb.store import KnowledgeBaseStore
from writer_agent.memory.service import SemanticMemoryService, default_memory_service
from writer_agent.observability import build_trace_tree, render_prometheus_metrics

FRONTEND_DIR = PROJECT_ROOT / "frontend"
EVAL_REPORT_JSON = PROJECT_ROOT / "eval" / "report.json"


class StartTaskRequest(BaseModel):
    tenant_id: str = Field(default="demo_tenant", min_length=1)
    brand_code: str = Field(default="nebula_cloud", min_length=1)
    prompt: str = Field(..., min_length=1)
    mode: str = Field(default="v2", pattern="^(v1|v2)$")
    require_human_approval: bool = True
    max_revisions: int = Field(default=2, ge=0, le=4)


class ResumeTaskRequest(BaseModel):
    tenant_id: str = Field(default="demo_tenant", min_length=1)
    outline: dict[str, Any] | None = None
    human_notes: str = ""


class CreateMemoryRequest(BaseModel):
    tenant_id: str = Field(default="demo_tenant", min_length=1)
    brand_code: str = Field(..., min_length=1)
    category: str = Field(default="writing_preference")
    content: str = Field(..., min_length=2)


class UpdateMemoryRequest(BaseModel):
    tenant_id: str = Field(default="demo_tenant", min_length=1)
    brand_code: str = Field(..., min_length=1)
    content: str | None = None
    category: str | None = None
    status: str | None = None


class ExtractMemoryRequest(BaseModel):
    tenant_id: str = Field(default="demo_tenant", min_length=1)
    brand_code: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    force: bool = True


def _sse_frame(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    *,
    db: AppDatabase | None = None,
    llm: LLMGateway | None = None,
    kb_store: KnowledgeBaseStore | None = None,
    memory_service: SemanticMemoryService | None = None,
    checkpoint_db_path: Path | None = None,
) -> FastAPI:
    app_db = db or default_db
    app_llm = llm or default_llm
    app_kb = kb_store or get_default_kb_store()
    app_mem = memory_service or SemanticMemoryService(db=app_db, llm=app_llm)
    app_cp = checkpoint_db_path or settings.checkpoint_db_path

    app = FastAPI(
        title="Verifiable Writer Agent Studio",
        version="0.2.0",
        description="LangGraph Multi-Agent + MCP Retrieval Guard + Semantic Long-Term Memory",
    )

    if FRONTEND_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")

    @app.get("/")
    async def index():
        idx = FRONTEND_DIR / "index.html"
        if not idx.exists():
            return {"service": "verifiable-writer-agent", "status": "ok"}
        return FileResponse(str(idx))

    @app.get("/healthz")
    async def healthz():
        return {
            "ok": True,
            "provider": settings.llm_provider,
            "kb_backend": settings.kb_backend,
            "routes": {
                role: settings.resolve_route(role).model  # type: ignore[arg-type]
                for role in ("planner", "researcher", "writer", "reviewer", "memory")
                if settings.llm_provider == "mock" or settings.llm_api_key
            },
        }

    @app.get("/api/brands")
    async def list_brands():
        brands = app_kb.list_brands()
        for b in brands:
            kb = app_kb.get_brand(b["brand_code"])
            boundaries = kb.get("boundaries", kb) if isinstance(kb, dict) else kb.boundaries
            b["redlines"] = boundaries.get("redlines", [])
            b["approved_claims"] = boundaries.get("approved_claims", [])
        return {"items": brands}

    @app.get("/api/tasks")
    async def list_tasks(
        tenant_id: str = Query(default="demo_tenant"),
        brand_code: str | None = Query(default=None),
    ):
        return {"items": app_db.list_tasks(tenant_id=tenant_id, brand_code=brand_code)}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str, tenant_id: str = Query(default="demo_tenant")):
        task = app_db.get_task(task_id)
        if task is None or task["tenant_id"] != tenant_id:
            raise HTTPException(status_code=404, detail="Task not found")
        drafts = app_db.list_drafts(tenant_id=tenant_id, task_id=task_id)
        usage = app_db.get_task_usage(task_id)
        messages = app_db.list_messages(task_id)
        return {
            "task": task,
            "drafts": drafts,
            "usage": usage,
            "messages": messages,
            "traces": app_db.list_traces(task_id),
        }

    @app.get("/api/tasks/{task_id}/trace")
    async def get_task_trace(task_id: str, tenant_id: str = Query(default="demo_tenant")):
        task = app_db.get_task(task_id)
        if task is None or task["tenant_id"] != tenant_id:
            raise HTTPException(status_code=404, detail="Task not found")
        traces = app_db.list_traces(task_id)
        return {
            "task_id": task_id,
            "status": task["status"],
            "trace_tree": build_trace_tree(traces),
            "usage": app_db.get_task_usage(task_id),
        }

    @app.post("/api/tasks/{task_id}/recover")
    async def recover_failed_task(task_id: str, tenant_id: str = Query(default="demo_tenant")):
        task = app_db.get_task(task_id)
        if task is None or task["tenant_id"] != tenant_id:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] == "completed":
            raise HTTPException(status_code=409, detail="Task is already completed")
        try:
            res = await run_v2_recover(
                task_id=task_id,
                db=app_db,
                llm=app_llm,
                kb_store=app_kb,
                memory_service=app_mem,
                checkpoint_db_path=app_cp,
            )
            return {
                "task_id": task_id,
                "status": res["status"],
                "recovered_from_checkpoint": True,
                "resumed_nodes": res.get("resumed_nodes", []),
                "saved_draft": res.get("saved_draft"),
                "review_report": res.get("review_report"),
                "usage_summary": res.get("usage_summary"),
                "traces": res.get("traces", app_db.list_traces(task_id)),
            }
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            app_db.update_task(task_id, status="failed", error_message=str(exc))
            raise HTTPException(status_code=500, detail=f"Checkpoint recovery failed: {exc}") from exc

    @app.get("/api/observability/summary")
    async def observability_summary(tenant_id: str | None = Query(default=None)):
        return app_db.get_observability_summary(tenant_id=tenant_id)

    @app.get("/metrics")
    async def prometheus_metrics():
        summary = app_db.get_observability_summary()
        return PlainTextResponse(
            content=render_prometheus_metrics(summary),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: str, tenant_id: str = Query(default="demo_tenant")):
        if not app_db.delete_task(task_id, tenant_id=tenant_id):
            raise HTTPException(status_code=404, detail="Task not found")
        return {"deleted": True}

    @app.post("/api/tasks/stream")
    async def start_task_stream(req: StartTaskRequest):
        try:
            app_kb.get_brand(req.brand_code)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        task = app_db.create_task(
            tenant_id=req.tenant_id,
            brand_code=req.brand_code,
            title=req.prompt[:60],
            mode=req.mode,
        )
        task_id = task["id"]
        app_db.add_message(task_id=task_id, role="user", content=req.prompt)

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def on_event(ev: str, data: dict[str, Any]) -> None:
                await queue.put((ev, data))

            async def worker() -> None:
                try:
                    await queue.put(("task_created", {"task": task}))
                    if req.mode == "v1":
                        res = await run_v1_baseline(
                            task_id=task_id,
                            tenant_id=req.tenant_id,
                            brand_code=req.brand_code,
                            user_request=req.prompt,
                            db=app_db,
                            llm=app_llm,
                            kb_store=app_kb,
                            memory_service=app_mem,
                            on_event=on_event,
                        )
                        await queue.put(("completed", res))
                    else:
                        res = await run_v2_start(
                            task_id=task_id,
                            tenant_id=req.tenant_id,
                            brand_code=req.brand_code,
                            user_request=req.prompt,
                            require_human_approval=req.require_human_approval,
                            max_revisions=req.max_revisions,
                            db=app_db,
                            llm=app_llm,
                            kb_store=app_kb,
                            memory_service=app_mem,
                            checkpoint_db_path=app_cp,
                            on_event=on_event,
                        )
                        if res["status"] == "awaiting_approval":
                            await queue.put(
                                (
                                    "awaiting_approval",
                                    {"task_id": task_id, "outline": res["outline"]},
                                )
                            )
                        else:
                            await queue.put(
                                (
                                    "completed",
                                    {
                                        "task_id": task_id,
                                        "mode": "v2",
                                        "saved_draft": res.get("saved_draft"),
                                        "review_report": res.get("review_report"),
                                        "review_history": res.get("review_history", []),
                                        "evidence": res.get("evidence", []),
                                        "memory_extract_result": res.get("memory_extract_result"),
                                        "usage_summary": res.get("usage_summary"),
                                        "termination_reason": res.get("termination_reason"),
                                        "traces": res.get("traces", app_db.list_traces(task_id)),
                                    },
                                )
                            )
                except Exception as exc:  # noqa: BLE001
                    app_db.update_task(task_id, status="failed", error_message=str(exc))
                    await queue.put(("error", {"task_id": task_id, "message": str(exc)}))
                finally:
                    await queue.put(None)

            bg = asyncio.create_task(worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ev, data = item
                    yield _sse_frame(ev, data)
            finally:
                if not bg.done():
                    bg.cancel()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/tasks/{task_id}/resume/stream")
    async def resume_task_stream(task_id: str, req: ResumeTaskRequest):
        task = app_db.get_task(task_id)
        if task is None or task["tenant_id"] != req.tenant_id:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] != "awaiting_approval":
            raise HTTPException(status_code=409, detail=f"Task status is '{task['status']}', not awaiting_approval")

        if req.human_notes.strip():
            app_db.add_message(task_id=task_id, role="user", content=req.human_notes.strip())

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def on_event(ev: str, data: dict[str, Any]) -> None:
                await queue.put((ev, data))

            async def worker() -> None:
                try:
                    res = await run_v2_resume(
                        task_id=task_id,
                        outline=req.outline,
                        human_notes=req.human_notes,
                        db=app_db,
                        llm=app_llm,
                        kb_store=app_kb,
                        memory_service=app_mem,
                        checkpoint_db_path=app_cp,
                        on_event=on_event,
                    )
                    await queue.put(
                        (
                            "completed",
                            {
                                "task_id": task_id,
                                "mode": "v2",
                                "saved_draft": res.get("saved_draft"),
                                "review_report": res.get("review_report"),
                                "review_history": res.get("review_history", []),
                                "evidence": res.get("evidence", []),
                                "memory_extract_result": res.get("memory_extract_result"),
                                "usage_summary": res.get("usage_summary"),
                                "termination_reason": res.get("termination_reason"),
                                "traces": res.get("traces", app_db.list_traces(task_id)),
                            },
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    app_db.update_task(task_id, status="failed", error_message=str(exc))
                    await queue.put(("error", {"task_id": task_id, "message": str(exc)}))
                finally:
                    await queue.put(None)

            bg = asyncio.create_task(worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ev, data = item
                    yield _sse_frame(ev, data)
            finally:
                if not bg.done():
                    bg.cancel()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Semantic Memory API ───────────────────────────────────────────

    @app.get("/api/memories")
    async def list_memories(
        tenant_id: str = Query(default="demo_tenant"),
        brand_code: str = Query(...),
        include_inactive: bool = Query(default=True),
    ):
        return {
            "items": app_mem.list_memories(
                tenant_id=tenant_id,
                brand_code=brand_code,
                include_inactive=include_inactive,
            )
        }

    @app.get("/api/memories/timeline")
    async def memory_timeline(
        tenant_id: str = Query(default="demo_tenant"),
        brand_code: str = Query(...),
    ):
        return {"items": app_mem.get_memory_timeline(tenant_id=tenant_id, brand_code=brand_code)}

    @app.post("/api/memories")
    async def create_memory(req: CreateMemoryRequest):
        try:
            item = app_mem.add_memory(
                tenant_id=req.tenant_id,
                brand_code=req.brand_code,
                content=req.content,
                category=req.category,
                source="manual",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": item}

    @app.patch("/api/memories/{memory_id}")
    async def patch_memory(memory_id: int, req: UpdateMemoryRequest):
        try:
            item = app_mem.update_memory(
                memory_id=memory_id,
                tenant_id=req.tenant_id,
                brand_code=req.brand_code,
                content=req.content,
                category=req.category,
                status=req.status,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if item is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"item": item}

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(
        memory_id: int,
        tenant_id: str = Query(default="demo_tenant"),
        brand_code: str = Query(...),
    ):
        if not app_mem.delete_memory(
            memory_id=memory_id,
            tenant_id=tenant_id,
            brand_code=brand_code,
        ):
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True}

    @app.post("/api/memories/extract")
    async def extract_memory(req: ExtractMemoryRequest):
        result = await app_mem.extract_from_task(
            task_id=req.task_id,
            tenant_id=req.tenant_id,
            brand_code=req.brand_code,
            force=req.force,
        )
        return result

    # ── Eval Benchmark API ────────────────────────────────────────────

    @app.get("/api/eval/report")
    async def get_eval_report():
        if not EVAL_REPORT_JSON.exists():
            return {"exists": False, "report": None}
        return {"exists": True, "report": json.loads(EVAL_REPORT_JSON.read_text(encoding="utf-8"))}

    @app.post("/api/eval/run")
    async def trigger_eval_run():
        from eval.run_eval import execute_benchmark

        report = await execute_benchmark(write_files=True)
        return {"exists": True, "report": report}

    return app


app = create_app()
