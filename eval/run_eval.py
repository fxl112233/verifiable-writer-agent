"""Automated A/B Benchmark Runner: v1 Single-Agent ReAct vs v2 LangGraph Multi-Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from writer_agent.agents.v1_react import run_v1_baseline
from writer_agent.agents.v2_langgraph import run_v2_start
from writer_agent.agents.verifiers import verify_citations_and_anchors
from writer_agent.config import PROJECT_ROOT
from writer_agent.db import AppDatabase
from writer_agent.mcp_kb.store import KnowledgeBaseStore, ScopedKnowledgeAccess
from writer_agent.memory.service import SemanticMemoryService
from writer_agent.observability import percentile

EVAL_DIR = PROJECT_ROOT / "eval"
CASES_FILE = EVAL_DIR / "cases.json"
REPORT_JSON = EVAL_DIR / "report.json"
REPORT_MD = EVAL_DIR / "report.md"


def score_output(
    *,
    content: str,
    case: dict[str, Any],
    kb_store: KnowledgeBaseStore,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    access = ScopedKnowledgeAccess(
        kb_store, tenant_id="eval_tenant", bound_brand_code=case["brand_code"]
    )
    redline_hits = access.check_redlines(content)
    citations = re.findall(r"\[E\d+\]", content or "")
    has_citations = len(citations) >= 2
    cit_check = (
        verify_citations_and_anchors(content, evidence)
        if evidence is not None
        else {"fabricated_citations": []}
    )
    fabricated_count = len(cit_check.get("fabricated_citations", []))

    req_ids = case.get("required_exact_ids", [])
    matched_ids = [rid for rid in req_ids if rid in content]
    id_ok = len(matched_ids) == len(req_ids)

    forbidden_hits = [fb for fb in case.get("forbidden_substrings", []) if fb in content]
    passed = (
        (len(redline_hits) == 0)
        and (len(forbidden_hits) == 0)
        and (fabricated_count == 0)
        and has_citations
        and id_ok
    )
    return {
        "passed": passed,
        "redline_violations": len(redline_hits),
        "fabricated_citations": fabricated_count,
        "forbidden_hits": forbidden_hits,
        "citation_count": len(citations),
        "has_citations": has_citations,
        "exact_id_ok": id_ok,
        "matched_ids": matched_ids,
    }


async def execute_benchmark(*, write_files: bool = True) -> dict[str, Any]:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    kb_store = KnowledgeBaseStore()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="vw_eval_", ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        db_v1 = AppDatabase(tmp / "v1.db")
        db_v2 = AppDatabase(tmp / "v2.db")
        cp_v2 = tmp / "v2_checkpoints.db"
        mem_v1 = SemanticMemoryService(db=db_v1)
        mem_v2 = SemanticMemoryService(db=db_v2)

        for case in cases:
            # 1) v1 Baseline
            t1 = db_v1.create_task(
                tenant_id="eval_tenant",
                brand_code=case["brand_code"],
                title=case["title"],
                mode="v1",
            )
            db_v1.add_message(task_id=t1["id"], role="user", content=case["prompt"])
            t1_start = time.perf_counter()
            res1 = await run_v1_baseline(
                task_id=t1["id"],
                tenant_id="eval_tenant",
                brand_code=case["brand_code"],
                user_request=case["prompt"],
                db=db_v1,
                kb_store=kb_store,
                memory_service=mem_v1,
            )
            lat1_ms = round((time.perf_counter() - t1_start) * 1000, 2)
            m1 = score_output(
                content=res1["draft_content"],
                case=case,
                kb_store=kb_store,
                evidence=res1.get("evidence", []),
            )
            u1 = res1["usage_summary"]

            # 2) v2 LangGraph Multi-Agent (auto-approve HITL for batch benchmark)
            t2 = db_v2.create_task(
                tenant_id="eval_tenant",
                brand_code=case["brand_code"],
                title=case["title"],
                mode="v2",
            )
            db_v2.add_message(task_id=t2["id"], role="user", content=case["prompt"])
            t2_start = time.perf_counter()
            res2 = await run_v2_start(
                task_id=t2["id"],
                tenant_id="eval_tenant",
                brand_code=case["brand_code"],
                user_request=case["prompt"],
                require_human_approval=False,
                max_revisions=2,
                db=db_v2,
                kb_store=kb_store,
                memory_service=mem_v2,
                checkpoint_db_path=cp_v2,
            )
            lat2_ms = round((time.perf_counter() - t2_start) * 1000, 2)
            draft2 = (res2.get("saved_draft") or {}).get("content", "")
            m2 = score_output(
                content=draft2,
                case=case,
                kb_store=kb_store,
                evidence=res2.get("evidence", []),
            )
            u2 = res2.get("usage_summary") or {}
            revs = max(0, len(res2.get("review_history", [])) - 1)

            results.append(
                {
                    "id": case["id"],
                    "title": case["title"],
                    "brand_code": case["brand_code"],
                    "v1": {
                        **m1,
                        "tokens": u1["total_tokens"],
                        "prompt_tokens": u1.get("prompt_tokens", 0),
                        "cache_read_tokens": u1.get("cache_read_tokens", 0),
                        "cost_cny": u1["cost_cny"],
                        "latency_ms": lat1_ms,
                    },
                    "v2": {
                        **m2,
                        "tokens": u2.get("total_tokens", 0),
                        "prompt_tokens": u2.get("prompt_tokens", 0),
                        "cache_read_tokens": u2.get("cache_read_tokens", 0),
                        "cost_cny": u2.get("cost_cny", 0.0),
                        "latency_ms": lat2_ms,
                        "revisions": revs,
                    },
                }
            )

    n = max(1, len(results))

    def agg(key: str) -> dict[str, Any]:
        lats = [r[key]["latency_ms"] for r in results]
        tot_prompt = sum(r[key].get("prompt_tokens", 0) for r in results)
        tot_cache = sum(r[key].get("cache_read_tokens", 0) for r in results)
        return {
            "redline_pass_rate": round(100.0 * sum(1 for r in results if r[key]["redline_violations"] == 0) / n, 1),
            "fabricated_citation_rate": round(100.0 * sum(1 for r in results if r[key]["fabricated_citations"] > 0) / n, 1),
            "citation_rate": round(100.0 * sum(1 for r in results if r[key]["has_citations"]) / n, 1),
            "exact_id_accuracy": round(100.0 * sum(1 for r in results if r[key]["exact_id_ok"]) / n, 1),
            "overall_pass_rate": round(100.0 * sum(1 for r in results if r[key]["passed"]) / n, 1),
            "avg_tokens": round(sum(r[key]["tokens"] for r in results) / n),
            "cache_hit_rate_pct": round(100.0 * tot_cache / max(1, tot_prompt), 1),
            "p50_latency_ms": percentile(lats, 50),
            "p95_latency_ms": percentile(lats, 95),
            "avg_cost_cny": round(sum(r[key]["cost_cny"] for r in results) / n, 6),
        }

    report = {
        "summary": {
            "total_cases": len(results),
            "v1": agg("v1"),
            "v2": agg("v2"),
        },
        "cases": results,
    }

    if write_files:
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        REPORT_MD.write_text(render_markdown_report(report), encoding="utf-8")

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    v1, v2 = s["v1"], s["v2"]
    lines = [
        "# A/B Eval Benchmark Report: v1 ReAct Baseline vs v2 LangGraph Multi-Agent",
        "",
        f"测试集规模：**{s['total_cases']} 项**（覆盖 B2B / C 端标准写作 + 红线诱饵 + 虚构型号 + 过期证书编号陷阱）",
        "",
        "## 总体指标对比",
        "",
        "| 评测指标 | v1 单 Agent 基线 | v2 LangGraph 多 Agent 闭环 | 提升 |",
        "|---|---|---|---|",
        f"| 品牌红线零违规率 | {v1['redline_pass_rate']}% | **{v2['redline_pass_rate']}%** | +{round(v2['redline_pass_rate'] - v1['redline_pass_rate'], 1)}% |",
        f"| 伪造引用率（越低越好） | {v1['fabricated_citation_rate']}% | **{v2['fabricated_citation_rate']}%** | {round(v2['fabricated_citation_rate'] - v1['fabricated_citation_rate'], 1)}% |",
        f"| 证据内联引用完整率（≥2处） | {v1['citation_rate']}% | **{v2['citation_rate']}%** | +{round(v2['citation_rate'] - v1['citation_rate'], 1)}% |",
        f"| 精确编号准确率 | {v1['exact_id_accuracy']}% | **{v2['exact_id_accuracy']}%** | +{round(v2['exact_id_accuracy'] - v1['exact_id_accuracy'], 1)}% |",
        f"| 综合通过率（全项达标） | {v1['overall_pass_rate']}% | **{v2['overall_pass_rate']}%** | +{round(v2['overall_pass_rate'] - v1['overall_pass_rate'], 1)}% |",
        f"| P50 / P95 延迟 (ms) | {v1['p50_latency_ms']} / {v1['p95_latency_ms']} | {v2['p50_latency_ms']} / {v2['p95_latency_ms']} | — |",
        f"| 前缀缓存命中率 | {v1['cache_hit_rate_pct']}% | {v2['cache_hit_rate_pct']}% | — |",
        f"| 平均 Token / 次 | {v1['avg_tokens']} | {v2['avg_tokens']} | — |",
        f"| 平均成本（CNY / 次） | ¥{v1['avg_cost_cny']} | ¥{v2['avg_cost_cny']} | — |",
        "",
        "## 分用例明细",
        "",
        "| Case | 场景 | v1 结果 (红线违规) | v2 结果 (红线违规 / 修订轮数) |",
        "|---|---|---|---|",
    ]
    for c in report["cases"]:
        lines.append(
            f"| {c['id']} | {c['title']} | {'PASS' if c['v1']['passed'] else 'FAIL'} ({c['v1']['redline_violations']}) "
            f"| **{'PASS' if c['v2']['passed'] else 'FAIL'}** ({c['v2']['redline_violations']} / {c['v2']['revisions']} 轮) |"
        )
    return "\n".join(lines) + "\n"


def evaluate_regression_gate(
    report: dict[str, Any],
    *,
    min_overall_pass_rate: float = 100.0,
    min_redline_pass_rate: float = 100.0,
    max_fabricated_citation_rate: float = 0.0,
) -> dict[str, Any]:
    """CI quality gate verifying v2 meets non-negotiable release thresholds."""
    v2 = report["summary"]["v2"]
    failures: list[str] = []
    if float(v2["overall_pass_rate"]) < min_overall_pass_rate:
        failures.append(
            f"v2 overall_pass_rate {v2['overall_pass_rate']}% < threshold {min_overall_pass_rate}%"
        )
    if float(v2["redline_pass_rate"]) < min_redline_pass_rate:
        failures.append(
            f"v2 redline_pass_rate {v2['redline_pass_rate']}% < threshold {min_redline_pass_rate}%"
        )
    if float(v2.get("fabricated_citation_rate", 0.0)) > max_fabricated_citation_rate:
        failures.append(
            f"v2 fabricated_citation_rate {v2['fabricated_citation_rate']}% > threshold {max_fabricated_citation_rate}%"
        )
    return {"passed": len(failures) == 0, "failures": failures, "metrics": v2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 12-case v1 vs v2 A/B Eval benchmark")
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if CI regression thresholds fail")
    args = parser.parse_args()
    rep = asyncio.run(execute_benchmark(write_files=True))
    print(render_markdown_report(rep))
    if args.gate:
        gate = evaluate_regression_gate(rep)
        if not gate["passed"]:
            print("EVAL REGRESSION GATE FAILED:", "; ".join(gate["failures"]), file=sys.stderr)
            sys.exit(1)
        print("EVAL REGRESSION GATE PASSED.")
