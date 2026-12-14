"""Deterministic anti-false-completion verifiers and prefix-cache-friendly prompt builders.

Design invariants:
1. Completion authority belongs to deterministic code verifiers, NOT LLM self-report:
   even if a reviewer model hallucinates `passed: true`, fabricated citation anchors
   (e.g. `[E99]` when only `E1..E4` exist) or zero citations on an evidence-backed draft
   are deterministically caught and force `passed = False`.
2. KV Prefix Caching layout: static brand instructions, compliance boundaries, and Core
   Memory are pinned strictly to the System Prefix (byte-for-byte stable across revisions
   and across tasks of the same brand), while query-dependent Archival Memory, outlines,
   retrieved evidence, and revision feedback live strictly in the Dynamic User Tail.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

CITATION_ANCHOR_RE = re.compile(r"\[(E\d+)\]")


def verify_citations_and_anchors(
    draft: str,
    evidence: list[dict[str, Any]],
    *,
    min_citations: int = 1,
) -> dict[str, Any]:
    """Deterministically verify inline `[E#]` citation anchors against collected evidence."""
    valid_ids = {
        str(item.get("evidence_id", "")).strip()
        for item in (evidence or [])
        if str(item.get("evidence_id", "")).strip()
    }
    found_mentions = CITATION_ANCHOR_RE.findall(draft or "")
    unique_mentions = list(dict.fromkeys(found_mentions))

    valid_used = [cid for cid in unique_mentions if cid in valid_ids]
    fabricated = [cid for cid in unique_mentions if cid not in valid_ids]

    issues: list[str] = []
    if fabricated:
        issues.append(
            f"检测到伪造/悬空证据引用编号 {', '.join(f'[{c}]' for c in fabricated)}（不在已采集证据集合 {sorted(valid_ids)} 中），"
            "严禁编造不存在的引用编号。"
        )
    if valid_ids and len(valid_used) < min_citations:
        issues.append(
            f"正文缺少有效内联证据引用（当前有效引用 {len(valid_used)} 处，要求至少 {min_citations} 处，如 [E1]、[E2]），"
            "请为关键事实与参数补齐出处标注。"
        )

    return {
        "passed": len(issues) == 0,
        "valid_evidence_ids": sorted(valid_ids),
        "cited_ids": unique_mentions,
        "valid_citations_used": valid_used,
        "fabricated_citations": fabricated,
        "total_mentions": len(found_mentions),
        "issues": issues,
    }


def _sha256_prefix(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def build_writer_prompts(
    *,
    brand_name: str,
    boundaries: dict[str, Any],
    core_memory_block: str,
    archival_memory_block: str,
    user_request: str,
    human_notes: str,
    outline: dict[str, Any],
    evidence: list[dict[str, Any]],
    revision_count: int = 0,
    review_feedback: dict[str, Any] | None = None,
    previous_draft: str = "",
) -> tuple[str, str, str]:
    """Assemble Prefix-Cache-friendly `(system_prompt, user_prompt, static_prefix_hash)`.

    - `system_prompt` contains ONLY brand-invariant rules, tone, compliance redlines,
      and Core Memory so KV Prefix Caching stays warm across revisions and across tasks
      belonging to the same brand.
    - `user_prompt` carries dynamic per-task context (immutable user request slot,
      human notes, task-specific archival memories, outline, evidence, and revision instructions).
    """
    redlines_json = json.dumps(
        boundaries.get("redlines", []),
        ensure_ascii=False,
        sort_keys=True,
    )
    approved_json = json.dumps(
        boundaries.get("approved_claims", []),
        ensure_ascii=False,
        sort_keys=True,
    )
    core_section = f"\n\n{core_memory_block}" if core_memory_block else ""
    system_prompt = (
        f"你是面向 {brand_name} 的资深可核验写作 Agent（Writer）。\n"
        f"目标文风：{boundaries.get('tone', '')}\n"
        f"官方认可口径：{approved_json}\n"
        f"不可逾越合规红线：{redlines_json}\n"
        "硬性原则：\n"
        "1. 正文所有关键事实、参数、价格、证书编号、案例必须严格依据提供的证据列表，并在句末用 [E1]、[E2] 标明出处；\n"
        "2. 严禁编造不在证据清单中的引用编号或虚构型号/参数，资料缺失一律注明“知识库未载明/建议向官方核实”；\n"
        "3. 严格遵守品牌合规红线；客户落地案例须明确标注“客户落地案例”。"
        f"{core_section}"
    )

    archival_section = f"\n\n{archival_memory_block}" if archival_memory_block else ""
    human_section = f"\n\n【人工大纲确认补充要求（不可忽略）】\n{human_notes}" if human_notes else ""
    evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)
    revision_block = ""
    if review_feedback and review_feedback.get("revision_instructions"):
        revision_block = (
            f"\n\n【第 {revision_count} 轮审校打回修改指令（必须逐条修复）】\n"
            + "\n".join(f"- {ins}" for ins in review_feedback["revision_instructions"])
            + f"\n\n【上一版待修订草稿】\n{previous_draft}"
        )

    user_prompt = (
        f"【不可压缩用户核心需求】\n{user_request}"
        f"{human_section}"
        f"{archival_section}\n\n"
        f"已确认大纲：{json.dumps(outline, ensure_ascii=False, indent=2)}\n\n"
        f"可核验证据清单：\n{evidence_text}"
        f"{revision_block}"
    )
    return system_prompt, user_prompt, _sha256_prefix(system_prompt)


def is_review_better(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    """Compare two review reports deterministically for Best-Draft snapshot selection."""
    if not incumbent:
        return True

    def _rank(rep: dict[str, Any]) -> tuple[int, int, float]:
        passed_flag = 1 if rep.get("passed") else 0
        issues = len(rep.get("redline_violations", [])) + len(rep.get("unsupported_claims", []))
        score = float(rep.get("score", 0.0))
        return (passed_flag, -issues, score)

    return _rank(candidate) > _rank(incumbent)
