"""SQLite persistence layer for tasks, messages, drafts, semantic memories, and usage."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from writer_agent.config import settings
from writer_agent.observability import compute_observability_summary
from writer_agent.pricing import (
    DEFAULT_PRICE_TABLE,
    ModelPriceSnapshot,
    aggregate_node_usage,
    compute_cost_cny,
    resolve_price,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    brand_code TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'v2',
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    outline_json TEXT,
    review_json TEXT,
    error_message TEXT,
    is_deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    brand_code TEXT NOT NULL,
    version_no INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    char_count INTEGER NOT NULL DEFAULT 0,
    review_score REAL NOT NULL DEFAULT 0,
    review_passed INTEGER NOT NULL DEFAULT 0,
    evidence_json TEXT,
    review_json TEXT,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_cny TEXT NOT NULL DEFAULT '0',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    brand_code TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'other',
    content TEXT NOT NULL,
    norm TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'llm',
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by INTEGER,
    evidence TEXT,
    hits INTEGER NOT NULL DEFAULT 1,
    is_deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    memory_tier TEXT NOT NULL DEFAULT 'archival',
    importance REAL NOT NULL DEFAULT 0.7,
    valid_from TEXT,
    valid_until TEXT,
    last_recalled_at TEXT,
    UNIQUE(tenant_id, brand_code, norm)
);

CREATE TABLE IF NOT EXISTS agent_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    trace_id TEXT NOT NULL DEFAULT '',
    span_id TEXT NOT NULL DEFAULT '',
    parent_span_id TEXT NOT NULL DEFAULT '',
    node_name TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0,
    route_decision TEXT,
    error_type TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    input_summary TEXT,
    output_summary TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_scans (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    brand_code TEXT NOT NULL,
    user_msg_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pricing_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    version_tag TEXT NOT NULL,
    input_per_1m TEXT NOT NULL,
    cache_read_per_1m TEXT NOT NULL,
    output_per_1m TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    draft_id INTEGER,
    tenant_id TEXT NOT NULL,
    brand_code TEXT NOT NULL,
    node_name TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    pricing_version TEXT NOT NULL,
    unit_input_price TEXT NOT NULL,
    unit_cache_price TEXT NOT NULL,
    unit_output_price TEXT NOT NULL,
    cost_cny TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_tasks_scope ON tasks(tenant_id, brand_code, is_deleted, updated_at);
CREATE INDEX IF NOT EXISTS ix_messages_task ON messages(task_id, id);
CREATE INDEX IF NOT EXISTS ix_memories_scope ON memories(tenant_id, brand_code, is_deleted, status, updated_at);
CREATE INDEX IF NOT EXISTS ix_usage_task ON usage_records(task_id, id);
CREATE INDEX IF NOT EXISTS ix_traces_task ON agent_traces(task_id, id);
"""


class AppDatabase:
    """Thread-safe SQLite repository with WAL mode and strict tenant/brand scoping."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.app_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._seed_default_pricing()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
            migrations = {
                "memory_tier": "TEXT NOT NULL DEFAULT 'archival'",
                "importance": "REAL NOT NULL DEFAULT 0.7",
                "valid_from": "TEXT",
                "valid_until": "TEXT",
                "last_recalled_at": "TEXT",
            }
            for name, definition in migrations.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {name} {definition}")
            conn.execute("UPDATE memories SET valid_from = created_at WHERE valid_from IS NULL")

            trace_cols = {row[1] for row in conn.execute("PRAGMA table_info(agent_traces)").fetchall()}
            trace_migrations = {
                "trace_id": "TEXT NOT NULL DEFAULT ''",
                "span_id": "TEXT NOT NULL DEFAULT ''",
                "parent_span_id": "TEXT NOT NULL DEFAULT ''",
                "error_type": "TEXT NOT NULL DEFAULT ''",
                "error_message": "TEXT NOT NULL DEFAULT ''",
            }
            for col_name, col_def in trace_migrations.items():
                if col_name not in trace_cols:
                    conn.execute(f"ALTER TABLE agent_traces ADD COLUMN {col_name} {col_def}")

    def _seed_default_pricing(self) -> None:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM pricing_versions").fetchone()[0]
            if existing:
                return
            now = utc_now()
            for snap in DEFAULT_PRICE_TABLE.values():
                conn.execute(
                    """
                    INSERT INTO pricing_versions
                    (model, version_tag, input_per_1m, cache_read_per_1m, output_per_1m, is_active, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        snap.model,
                        snap.version_tag,
                        str(snap.input_per_1m),
                        str(snap.cache_read_per_1m),
                        str(snap.output_per_1m),
                        now,
                    ),
                )

    def get_active_price(self, model: str) -> ModelPriceSnapshot:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT model, version_tag, input_per_1m, cache_read_per_1m, output_per_1m
                FROM pricing_versions
                WHERE LOWER(model) = LOWER(?) AND is_active = 1
                ORDER BY id DESC LIMIT 1
                """,
                (model,),
            ).fetchone()
            if row:
                return ModelPriceSnapshot(
                    model=row["model"],
                    version_tag=row["version_tag"],
                    input_per_1m=Decimal(row["input_per_1m"]),
                    cache_read_per_1m=Decimal(row["cache_read_per_1m"]),
                    output_per_1m=Decimal(row["output_per_1m"]),
                )
        return resolve_price(model)

    def set_model_price(
        self,
        *,
        model: str,
        version_tag: str,
        input_per_1m: Decimal,
        cache_read_per_1m: Decimal,
        output_per_1m: Decimal,
    ) -> ModelPriceSnapshot:
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE pricing_versions SET is_active = 0 WHERE LOWER(model) = LOWER(?)",
                (model,),
            )
            conn.execute(
                """
                INSERT INTO pricing_versions
                (model, version_tag, input_per_1m, cache_read_per_1m, output_per_1m, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    model,
                    version_tag,
                    str(input_per_1m),
                    str(cache_read_per_1m),
                    str(output_per_1m),
                    now,
                ),
            )
        return self.get_active_price(model)

    # ── Tasks & Messages ──────────────────────────────────────────────

    def create_task(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        title: str,
        mode: str = "v2",
        task_id: str | None = None,
    ) -> dict[str, Any]:
        tid = task_id or f"task_{uuid.uuid4().hex[:12]}"
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, tenant_id, brand_code, mode, title, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (tid, tenant_id, brand_code, mode, title[:180], now, now),
            )
        return self.get_task(tid)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ? AND is_deleted = 0",
                (task_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_tasks(self, *, tenant_id: str, brand_code: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if brand_code:
                rows = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE tenant_id = ? AND brand_code = ? AND is_deleted = 0
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (tenant_id, brand_code, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE tenant_id = ? AND is_deleted = 0
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (tenant_id, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_task(
        self,
        task_id: str,
        *,
        status: str | None = None,
        title: str | None = None,
        outline: dict | None = None,
        review: dict | None = None,
        error_message: str | None = None,
    ) -> None:
        sets = ["updated_at = ?"]
        vals: list[Any] = [utc_now()]
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if title is not None:
            sets.append("title = ?")
            vals.append(title[:180])
        if outline is not None:
            sets.append("outline_json = ?")
            vals.append(json.dumps(outline, ensure_ascii=False))
        if review is not None:
            sets.append("review_json = ?")
            vals.append(json.dumps(review, ensure_ascii=False))
        if error_message is not None:
            sets.append("error_message = ?")
            vals.append(error_message)
        vals.append(task_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id = ?", vals)

    def delete_task(self, task_id: str, *, tenant_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE tasks SET is_deleted = 1, updated_at = ? WHERE id = ? AND tenant_id = ? AND is_deleted = 0",
                (utc_now(), task_id, tenant_id),
            )
            return cur.rowcount > 0

    def add_message(
        self,
        *,
        task_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (task_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    role,
                    content,
                    json.dumps(metadata, ensure_ascii=False) if metadata else None,
                    utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_messages(self, task_id: str, *, role: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if role:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE task_id = ? AND role = ? ORDER BY id ASC",
                    (task_id, role),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE task_id = ? ORDER BY id ASC",
                    (task_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    # ── Drafts & Usage ────────────────────────────────────────────────

    def save_draft(
        self,
        *,
        task_id: str,
        tenant_id: str,
        brand_code: str,
        title: str,
        content: str,
        review_score: float,
        review_passed: bool,
        evidence: list[dict],
        review: dict,
    ) -> dict[str, Any]:
        usage = self.get_task_usage(task_id)
        char_count = len("".join(content.split()))
        now = utc_now()
        with self._lock, self._connect() as conn:
            prev_ver = conn.execute(
                "SELECT COALESCE(MAX(version_no), 0) FROM drafts WHERE task_id = ?",
                (task_id,),
            ).fetchone()[0]
            version_no = int(prev_ver) + 1
            cur = conn.execute(
                """
                INSERT INTO drafts
                (task_id, tenant_id, brand_code, version_no, title, content, char_count,
                 review_score, review_passed, evidence_json, review_json, total_tokens, cost_cny, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    tenant_id,
                    brand_code,
                    version_no,
                    title,
                    content,
                    char_count,
                    float(review_score),
                    1 if review_passed else 0,
                    json.dumps(evidence, ensure_ascii=False),
                    json.dumps(review, ensure_ascii=False),
                    int(usage["total_tokens"]),
                    str(usage["cost_cny"]),
                    now,
                ),
            )
            draft_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE usage_records SET draft_id = ? WHERE task_id = ? AND draft_id IS NULL",
                (draft_id, task_id),
            )
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
            return dict(row)

    def list_drafts(self, *, tenant_id: str, brand_code: str | None = None, task_id: str | None = None) -> list[dict[str, Any]]:
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant_id]
        if brand_code:
            clauses.append("brand_code = ?")
            params.append(brand_code)
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM drafts WHERE {' AND '.join(clauses)} ORDER BY id DESC",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def record_usage(
        self,
        *,
        task_id: str,
        tenant_id: str,
        brand_code: str,
        node_name: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read_tokens: int = 0,
    ) -> dict[str, Any]:
        snap = self.get_active_price(model)
        cost = compute_cost_cny(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read_tokens,
            snapshot=snap,
        )
        total = int(prompt_tokens) + int(completion_tokens)
        now = utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO usage_records
                (task_id, tenant_id, brand_code, node_name, model,
                 prompt_tokens, cache_read_tokens, completion_tokens, total_tokens,
                 pricing_version, unit_input_price, unit_cache_price, unit_output_price, cost_cny, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    tenant_id,
                    brand_code,
                    node_name,
                    model,
                    int(prompt_tokens),
                    int(cache_read_tokens),
                    int(completion_tokens),
                    total,
                    snap.version_tag,
                    str(snap.input_per_1m),
                    str(snap.cache_read_per_1m),
                    str(snap.output_per_1m),
                    str(cost),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM usage_records WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def get_task_usage(self, task_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM usage_records WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return aggregate_node_usage([dict(r) for r in rows])

    def record_trace(
        self,
        *,
        task_id: str,
        node_name: str,
        agent_role: str,
        status: str,
        latency_ms: float,
        route_decision: str = "",
        input_summary: str = "",
        output_summary: str = "",
        trace_id: str = "",
        span_id: str = "",
        parent_span_id: str = "",
        error_type: str = "",
        error_message: str = "",
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_traces
                (task_id, trace_id, span_id, parent_span_id, node_name, agent_role, status,
                 latency_ms, route_decision, error_type, error_message, input_summary, output_summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    trace_id,
                    span_id,
                    parent_span_id,
                    node_name,
                    agent_role,
                    status,
                    float(latency_ms),
                    route_decision,
                    error_type,
                    error_message,
                    input_summary,
                    output_summary,
                    utc_now(),
                ),
            )
            row = conn.execute("SELECT * FROM agent_traces WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_traces(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_traces WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_observability_summary(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if tenant_id:
                tasks = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM tasks WHERE tenant_id = ? AND is_deleted = 0",
                        (tenant_id,),
                    ).fetchall()
                ]
                traces = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT tr.* FROM agent_traces tr
                        JOIN tasks t ON t.id = tr.task_id
                        WHERE t.tenant_id = ? AND t.is_deleted = 0
                        ORDER BY tr.id ASC
                        """,
                        (tenant_id,),
                    ).fetchall()
                ]
                usage = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM usage_records WHERE tenant_id = ? ORDER BY id ASC",
                        (tenant_id,),
                    ).fetchall()
                ]
            else:
                tasks = [dict(r) for r in conn.execute("SELECT * FROM tasks WHERE is_deleted = 0").fetchall()]
                traces = [dict(r) for r in conn.execute("SELECT * FROM agent_traces ORDER BY id ASC").fetchall()]
                usage = [dict(r) for r in conn.execute("SELECT * FROM usage_records ORDER BY id ASC").fetchall()]
        return compute_observability_summary(tasks=tasks, traces=traces, usage_records=usage)


default_db = AppDatabase()
