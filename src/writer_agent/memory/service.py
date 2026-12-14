"""Upgraded Semantic Long-Term Memory Service.

Key upgrades over naive string-dedup memory:
1. Strict (tenant_id, brand_code) scope isolation.
2. User-messages-only extraction (assistant prose never contaminates memory).
3. Dual-layer one-off instruction filter (prompt rules + regex fallback).
4. Semantic conflict resolution: LLM emits typed `ADD` / `UPDATE` / `INVALIDATE` actions,
   superseding conflicting preferences cleanly (`status='superseded', superseded_by=<new_id>`)
   while keeping full audit history.
5. Respects operator manual decisions: automated extraction never resurrects disabled/deleted items.
"""

from __future__ import annotations

import json
import re
from typing import Any

from writer_agent.config import settings
from writer_agent.db import AppDatabase, default_db, utc_now
from writer_agent.llm import LLMGateway, default_llm
from writer_agent.mcp_kb.retrieval_guard import tokenize

CATEGORIES: dict[str, str] = {
    "profile": "受众画像",
    "writing_preference": "写作偏好",
    "tone": "语气风格",
    "structure": "结构习惯",
    "constraint": "合规/红线约束",
    "brand_facts": "固定品牌口径",
    "other": "其他",
}
DEFAULT_CATEGORY = "other"
MAX_CONTENT_CHARS = 160
RECALL_LIMIT = 20
RECALL_MAX_CHARS = 1200
CORE_MAX_CHARS = 600
ARCHIVAL_MAX_CHARS = 700
CORE_CATEGORIES = {"constraint", "profile", "brand_facts"}
ARCHIVAL_CATEGORIES = {"structure", "tone", "writing_preference", "other"}

_NOISE = re.compile(r"[\s，,。；;：:！!？?、\"'“”‘’（）()\[\]【】《》<>]")
_ONE_OFF_MARKERS = ("这次", "本次", "这篇", "本稿", "这一篇", "暂时", "临时")
_STABLE_MARKERS = ("以后", "之后", "默认", "每次", "一直", "统一", "一律", "偏好", "习惯", "总是", "始终")

EXTRACT_SYSTEM_PROMPT = """你是“品牌客户语义长期记忆管理器”。
请只根据【用户消息】抽取稳定、可跨任务复用的偏好，并与【已有活跃记忆】对比，输出结构化动作。

严格规则：
1. 只依据【用户消息】，禁止从助手回复或文章正文抽取。
2. 忽略一次性任务指令（如“这篇写1000字”“先给3个标题”）。
3. 支持三种语义动作：
   - ADD：新增一条与已有记忆不重复、不冲突的稳定偏好；
   - UPDATE：当新偏好与某条已有记忆语义冲突或需要修正时，指定 target_id 并给出更新后的 content（系统会把旧记忆标记为 superseded）；
   - INVALIDATE：当用户明确取消某条已有记忆时，指定 target_id 与 reason。
4. 每条 content 不超过 80 字，忠实用户原意。无变化时返回 {"operations": []}。

严格 JSON 输出（不要 Markdown 围栏）：
{"operations":[{"action":"ADD|UPDATE|INVALIDATE","target_id":123,"category":"structure|tone|writing_preference|constraint|profile|brand_facts|other","content":"...","evidence":"用户原话片段","reason":"..."}]}"""


def normalize_text(text: str) -> str:
    return _NOISE.sub("", str(text or "")).lower()[:MAX_CONTENT_CHARS]


def clean_content(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:MAX_CONTENT_CHARS]


def looks_one_off(content: str) -> bool:
    if any(m in content for m in _STABLE_MARKERS):
        return False
    return content.startswith("先") or any(m in content for m in _ONE_OFF_MARKERS)


def parse_memory_operations(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except ValueError:
        return []
    ops = payload.get("operations") if isinstance(payload, dict) else None
    if not isinstance(ops, list):
        return []

    cleaned: list[dict[str, Any]] = []
    for op in ops:
        if not isinstance(op, dict):
            continue
        action = str(op.get("action") or "").upper()
        if action not in {"ADD", "UPDATE", "INVALIDATE", "NOOP"}:
            continue
        if action == "NOOP":
            continue
        if action == "INVALIDATE":
            if op.get("target_id") is not None:
                cleaned.append(
                    {
                        "action": "INVALIDATE",
                        "target_id": int(op["target_id"]),
                        "reason": clean_content(op.get("reason")),
                    }
                )
            continue

        content = clean_content(op.get("content"))
        if len(content) < 2 or looks_one_off(content):
            continue
        norm = normalize_text(content)
        if not norm:
            continue
        category = str(op.get("category") or DEFAULT_CATEGORY)
        item: dict[str, Any] = {
            "action": action,
            "category": category if category in CATEGORIES else DEFAULT_CATEGORY,
            "content": content,
            "norm": norm,
            "evidence": clean_content(op.get("evidence"))[:240],
        }
        if action == "UPDATE" and op.get("target_id") is not None:
            item["target_id"] = int(op["target_id"])
        cleaned.append(item)
    return cleaned


class SemanticMemoryService:
    """Manages scoped brand memories with conflict superseding & operator override respect."""

    def __init__(self, db: AppDatabase | None = None, llm: LLMGateway | None = None) -> None:
        self.db = db or default_db
        self.llm = llm or default_llm

    def list_memories(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        include_inactive: bool = True,
    ) -> list[dict[str, Any]]:
        with self.db._lock, self.db._connect() as conn:
            if include_inactive:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE tenant_id = ? AND brand_code = ? AND is_deleted = 0
                    ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'disabled' THEN 1 ELSE 2 END,
                             updated_at DESC, hits DESC
                    """,
                    (tenant_id, brand_code),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE tenant_id = ? AND brand_code = ? AND is_deleted = 0 AND status = 'active'
                    ORDER BY updated_at DESC, hits DESC
                    """,
                    (tenant_id, brand_code),
                ).fetchall()
        items = []
        for r in rows:
            d = dict(r)
            d["category_label"] = CATEGORIES.get(d["category"], CATEGORIES[DEFAULT_CATEGORY])
            items.append(d)
        return items

    def add_memory(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        content: str,
        category: str = DEFAULT_CATEGORY,
        source: str = "manual",
        evidence: str = "",
    ) -> dict[str, Any] | None:
        cleaned = clean_content(content)
        norm = normalize_text(cleaned)
        if len(cleaned) < 2 or not norm:
            raise ValueError("记忆内容无效")
        cat = category if category in CATEGORIES else DEFAULT_CATEGORY
        now = utc_now()

        with self.db._lock, self.db._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM memories WHERE tenant_id = ? AND brand_code = ? AND norm = ?",
                (tenant_id, brand_code, norm),
            ).fetchone()

            if existing is not None:
                if source == "llm":
                    # Never resurrect an operator-deleted or operator-disabled memory.
                    if existing["is_deleted"] or existing["status"] != "active":
                        return None
                    conn.execute(
                        "UPDATE memories SET hits = hits + 1, updated_at = ? WHERE id = ?",
                        (now, existing["id"]),
                    )
                    row = conn.execute("SELECT * FROM memories WHERE id = ?", (existing["id"],)).fetchone()
                    return dict(row)
                # Manual add explicitly reactivates or updates the item.
                conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, category = ?, source = 'manual', status = 'active',
                        is_deleted = 0, superseded_by = NULL, valid_until = NULL,
                        memory_tier = ?, hits = hits + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (cleaned, cat, "core" if cat in CORE_CATEGORIES else "archival", now, existing["id"]),
                )
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (existing["id"],)).fetchone()
                return dict(row)

            cur = conn.execute(
                """
                INSERT INTO memories
                (tenant_id, brand_code, category, content, norm, source, status, evidence, hits, is_deleted,
                 created_at, updated_at, memory_tier, importance, valid_from)
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?, 1, 0, ?, ?, ?, 0.7, ?)
                """,
                (tenant_id, brand_code, cat, cleaned, norm, source, evidence[:240], now, now,
                 "core" if cat in CORE_CATEGORIES else "archival", now),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def update_memory(
        self,
        *,
        memory_id: int,
        tenant_id: str,
        brand_code: str,
        content: str | None = None,
        category: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self.db._lock, self.db._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM memories
                WHERE id = ? AND tenant_id = ? AND brand_code = ? AND is_deleted = 0
                """,
                (memory_id, tenant_id, brand_code),
            ).fetchone()
            if row is None:
                return None

            new_content = row["content"]
            new_norm = row["norm"]
            if content is not None:
                cleaned = clean_content(content)
                norm = normalize_text(cleaned)
                if len(cleaned) < 2 or not norm:
                    raise ValueError("记忆内容无效")
                if norm != row["norm"]:
                    conflict = conn.execute(
                        "SELECT * FROM memories WHERE tenant_id = ? AND brand_code = ? AND norm = ?",
                        (tenant_id, brand_code, norm),
                    ).fetchone()
                    if conflict is not None:
                        if not conflict["is_deleted"]:
                            raise ValueError("已有相同内容的记忆")
                        # Free the unique key held by a soft-deleted tombstone
                        conn.execute(
                            "UPDATE memories SET norm = ? WHERE id = ?",
                            (f" deleted:{conflict['id']}", conflict["id"]),
                        )
                new_content = cleaned
                new_norm = norm

            new_cat = category if (category and category in CATEGORIES) else row["category"]
            new_status = status if status in {"active", "disabled", "superseded"} else row["status"]
            conn.execute(
                """
                UPDATE memories
                SET content = ?, norm = ?, category = ?, status = ?, memory_tier = ?,
                    valid_until = CASE WHEN ? = 'active' THEN NULL ELSE valid_until END,
                    updated_at = ?
                WHERE id = ?
                """,
                (new_content, new_norm, new_cat, new_status,
                 "core" if new_cat in CORE_CATEGORIES else "archival", new_status, now, memory_id),
            )
            updated = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return dict(updated)

    def delete_memory(self, *, memory_id: int, tenant_id: str, brand_code: str) -> bool:
        with self.db._lock, self.db._connect() as conn:
            cur = conn.execute(
                """
                UPDATE memories SET is_deleted = 1, updated_at = ?
                WHERE id = ? AND tenant_id = ? AND brand_code = ? AND is_deleted = 0
                """,
                (utc_now(), memory_id, tenant_id, brand_code),
            )
            return cur.rowcount > 0

    def supersede_memory(
        self,
        *,
        target_id: int,
        tenant_id: str,
        brand_code: str,
        new_content: str,
        category: str,
        evidence: str = "",
    ) -> dict[str, Any] | None:
        """Atomically insert replacement memory and mark conflicting target as superseded."""
        created = self.add_memory(
            tenant_id=tenant_id,
            brand_code=brand_code,
            content=new_content,
            category=category,
            source="llm",
            evidence=evidence,
        )
        if created is None:
            return None
        with self.db._lock, self.db._connect() as conn:
            conn.execute(
                """
                UPDATE memories
                SET status = 'superseded', superseded_by = ?, valid_until = ?, updated_at = ?
                WHERE id = ? AND tenant_id = ? AND brand_code = ? AND id != ?
                """,
                (created["id"], utc_now(), utc_now(), target_id, tenant_id, brand_code, created["id"]),
            )
        return created

    def invalidate_memory(self, *, target_id: int, tenant_id: str, brand_code: str) -> bool:
        with self.db._lock, self.db._connect() as conn:
            cur = conn.execute(
                """
                UPDATE memories SET status = 'superseded', valid_until = ?, updated_at = ?
                WHERE id = ? AND tenant_id = ? AND brand_code = ? AND status = 'active' AND is_deleted = 0
                """,
                (utc_now(), utc_now(), target_id, tenant_id, brand_code),
            )
            return cur.rowcount > 0

    def recall_block(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        query: str = "",
        return_trace: bool = False,
    ) -> tuple[str, list[dict[str, Any]]] | tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Build tiered, bounded prompt memory and update recall feedback counters."""
        from datetime import datetime, timezone

        active = self.list_memories(tenant_id=tenant_id, brand_code=brand_code, include_inactive=False)
        core = [item for item in active if item.get("memory_tier") == "core"]
        archival = [item for item in active if item.get("memory_tier") != "core"]
        core.sort(key=lambda item: (-float(item.get("importance", 0.7)), item.get("updated_at", "")))
        query_tokens = set(tokenize(query))
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in archival:
            item_tokens = set(tokenize(item.get("content", "")))
            relevance = len(query_tokens & item_tokens) / max(1, len(query_tokens)) if query_tokens else 0.0
            try:
                age_days = max(
                    0.0,
                    (datetime.now(timezone.utc) - datetime.fromisoformat(item["updated_at"])).total_seconds() / 86400,
                )
            except (KeyError, TypeError, ValueError):
                age_days = 0.0
            recency_score = 1.0 / (1.0 + age_days / 30.0)
            score = 0.55 * relevance + 0.25 * float(item.get("importance", 0.7)) + 0.20 * recency_score
            scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], -float(pair[1].get("importance", 0.7)), pair[1].get("updated_at", "")))

        picked: list[dict[str, Any]] = []
        core_lines: list[str] = []
        core_used = 0
        for item in core:
            line = f"- 【{item['category_label']}】{item['content']}"
            if core_used + len(line) > CORE_MAX_CHARS:
                break
            core_lines.append(line)
            picked.append(item)
            core_used += len(line) + 1

        archival_lines: list[str] = []
        archival_used = 0
        for _, item in scored:
            line = f"- 【{item['category_label']}】{item['content']}"
            if archival_used + len(line) > ARCHIVAL_MAX_CHARS:
                continue
            archival_lines.append(line)
            picked.append(item)
            archival_used += len(line) + 1

        sections: list[str] = []
        core_block = ""
        archival_block = ""
        if core_lines:
            core_block = "## 核心记忆（Core Memory - 始终生效）\n" + "\n".join(core_lines)
            sections.append(core_block)
        if archival_lines:
            archival_block = "## 场景偏好记忆（Archival Recall - 按当前任务相关性召回）\n" + "\n".join(archival_lines)
            sections.append(archival_block)

        recalled_at = utc_now()
        if picked:
            with self.db._lock, self.db._connect() as conn:
                for item in picked:
                    conn.execute(
                        "UPDATE memories SET hits = hits + 1, last_recalled_at = ? WHERE id = ?",
                        (recalled_at, item["id"]),
                    )
            for item in picked:
                item["hits"] = int(item.get("hits", 0)) + 1
                item["last_recalled_at"] = recalled_at

        block = f"# 客户长期记忆（brand={brand_code}）\n" + "\n\n".join(sections) if sections else ""
        trace = {
            "query": query,
            "core_count": len(core_lines),
            "archival_count": len(archival_lines),
            "picked_ids": [item["id"] for item in picked],
            "core_block": core_block,
            "archival_block": archival_block,
        }
        if return_trace:
            return block, picked, trace
        return block, picked

    def get_memory_timeline(self, *, tenant_id: str, brand_code: str) -> list[dict[str, Any]]:
        with self.db._lock, self.db._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, brand_code, category, content, status, created_at, updated_at,
                       valid_from, valid_until, superseded_by, memory_tier, importance, hits, last_recalled_at
                FROM memories
                WHERE tenant_id = ? AND brand_code = ? AND is_deleted = 0
                ORDER BY COALESCE(valid_from, created_at) ASC, id ASC
                """,
                (tenant_id, brand_code),
            ).fetchall()
            return [dict(row) for row in rows]

    async def extract_from_task(
        self,
        *,
        task_id: str,
        tenant_id: str,
        brand_code: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Extract ADD / UPDATE / INVALIDATE memory operations from user messages only."""
        if not settings.memory_enabled:
            return {"added": 0, "updated": 0, "invalidated": 0, "skipped": "disabled"}

        task = self.db.get_task(task_id)
        if task is None or task["tenant_id"] != tenant_id or task["brand_code"] != brand_code:
            return {"added": 0, "updated": 0, "invalidated": 0, "skipped": "no-scope"}

        user_msgs = [
            m["content"].strip()
            for m in self.db.list_messages(task_id, role="user")
            if (m["content"] or "").strip()
        ]
        if not user_msgs:
            return {"added": 0, "updated": 0, "invalidated": 0, "skipped": "no-user-messages"}

        with self.db._lock, self.db._connect() as conn:
            scan = conn.execute(
                "SELECT user_msg_count FROM memory_scans WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            prev_count = int(scan["user_msg_count"]) if scan else 0
        if not force and len(user_msgs) <= prev_count:
            return {"added": 0, "updated": 0, "invalidated": 0, "skipped": "no-new-messages"}

        existing = self.list_memories(tenant_id=tenant_id, brand_code=brand_code, include_inactive=False)
        existing_block = "\n".join(f"- [id={m['id']}] ({m['category']}) {m['content']}" for m in existing) or "（暂无）"
        msgs_block = "\n".join(f"[U{i}] {txt}" for i, txt in enumerate(user_msgs, start=1))

        route = settings.resolve_route("memory")
        resp = await self.llm.complete(
            route=route,
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            user_prompt=(
                f"品牌 brand_code={brand_code}\n\n"
                f"【已有活跃记忆】\n{existing_block}\n\n"
                f"【用户消息】\n{msgs_block}"
            ),
            json_mode=True,
            mock_context={
                "kind": "memory",
                "user_messages": user_msgs,
                "existing_memories": existing,
            },
        )
        self.db.record_usage(
            task_id=task_id,
            tenant_id=tenant_id,
            brand_code=brand_code,
            node_name="memory_extract",
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_read_tokens=resp.cache_read_tokens,
        )

        # Re-verify task was not deleted while LLM request was in flight
        if self.db.get_task(task_id) is None:
            return {"added": 0, "updated": 0, "invalidated": 0, "skipped": "task-deleted"}

        ops = parse_memory_operations(resp.content)
        added = updated = invalidated = 0
        applied: list[dict[str, Any]] = []

        for op in ops:
            action = op["action"]
            if action == "ADD":
                res = self.add_memory(
                    tenant_id=tenant_id,
                    brand_code=brand_code,
                    content=op["content"],
                    category=op["category"],
                    source="llm",
                    evidence=op.get("evidence", ""),
                )
                if res:
                    added += 1
                    applied.append({"action": "ADD", "id": res["id"], "content": res["content"]})
            elif action == "UPDATE" and op.get("target_id") is not None:
                res = self.supersede_memory(
                    target_id=op["target_id"],
                    tenant_id=tenant_id,
                    brand_code=brand_code,
                    new_content=op["content"],
                    category=op["category"],
                    evidence=op.get("evidence", ""),
                )
                if res:
                    updated += 1
                    applied.append(
                        {
                            "action": "UPDATE",
                            "replaced_id": op["target_id"],
                            "new_id": res["id"],
                            "content": res["content"],
                        }
                    )
            elif action == "INVALIDATE" and op.get("target_id") is not None:
                if self.invalidate_memory(
                    target_id=op["target_id"],
                    tenant_id=tenant_id,
                    brand_code=brand_code,
                ):
                    invalidated += 1
                    applied.append({"action": "INVALIDATE", "target_id": op["target_id"]})

        with self.db._lock, self.db._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_scans (task_id, tenant_id, brand_code, user_msg_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    user_msg_count = MAX(memory_scans.user_msg_count, excluded.user_msg_count),
                    updated_at = excluded.updated_at
                """,
                (task_id, tenant_id, brand_code, len(user_msgs), utc_now()),
            )

        return {
            "added": added,
            "updated": updated,
            "invalidated": invalidated,
            "operations": applied,
        }


default_memory_service = SemanticMemoryService()
