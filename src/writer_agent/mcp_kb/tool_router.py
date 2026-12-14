"""Progressive Disclosure & Tool RAG Router for Large Toolsets.

Solves context-window explosion and Tool Selection Confusion when an Agent integrates
dozens or hundreds of external MCP / API tools:
1. Static Role / Risk Filtering: excludes unauthorized or mutating tools before indexing.
2. Stage 1 — Compact Static Tool Index (Prefix-Cache-Friendly): injects only a sorted,
   one-line-per-tool directory (`[domain] name: short_summary`) plus two tiny meta-tools
   (`search_tools`, `load_tool_schemas`), keeping the System Prefix stable and compact.
3. Stage 2 — Tool RAG & Lazy Schema Loading: dynamically retrieves Top-K candidate tools
   via CJK+ASCII BM25 over tool metadata and lazily loads full JSON Schemas only for the
   selected batch (`<= max_batch`), reducing prompt schema tokens by 80%+ on large catalogs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from writer_agent.mcp_kb.retrieval_guard import tokenize

RiskLevel = Literal["read", "write", "admin"]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a discoverable MCP or API tool."""

    name: str
    domain: str
    short_summary: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    tags: tuple[str, ...] = ()
    read_only: bool = True
    risk_level: RiskLevel = "read"

    def to_mcp_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": f"[{self.domain}] {self.short_summary}",
            "inputSchema": self.input_schema,
        }


class ProgressiveToolRegistry:
    """Registry supporting compact static directory indexing, Tool RAG search, and lazy schema loading."""

    def __init__(self, tools: Sequence[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.register_many(tools)

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def register_many(self, specs: Sequence[ToolSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def _permitted_tools(
        self,
        *,
        allowed_tools: set[str] | None = None,
        read_only_only: bool = True,
        domain: str | None = None,
    ) -> list[ToolSpec]:
        out: list[ToolSpec] = []
        for name in sorted(self._tools):
            spec = self._tools[name]
            if read_only_only and (not spec.read_only or spec.risk_level != "read"):
                continue
            if allowed_tools is not None and spec.name not in allowed_tools:
                continue
            if domain and spec.domain.lower() != domain.strip().lower():
                continue
            out.append(spec)
        return out

    def render_compact_index(
        self,
        *,
        allowed_tools: set[str] | None = None,
        read_only_only: bool = True,
    ) -> str:
        """Render a deterministic, sorted, prefix-cache-friendly compact tool catalog."""
        permitted = self._permitted_tools(allowed_tools=allowed_tools, read_only_only=read_only_only)
        if not permitted:
            return "(no tools available for this role)"
        lines = ["# Available Tool Directory (call `search_tools` / `load_tool_schemas` on demand)"]
        for spec in sorted(permitted, key=lambda s: (s.domain, s.name)):
            lines.append(f"- [{spec.domain}] {spec.name}: {spec.short_summary}")
        return "\n".join(lines)

    def search_tools(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain: str | None = None,
        allowed_tools: set[str] | None = None,
        read_only_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Tool RAG: rank permitted tools by BM25 over name, domain, summary, tags, and param keys."""
        permitted = self._permitted_tools(
            allowed_tools=allowed_tools,
            read_only_only=read_only_only,
            domain=domain,
        )
        if not permitted:
            return []

        q_tokens = tokenize(query)
        q_lower = (query or "").strip().lower()
        doc_tokens: list[list[str]] = []
        df: Counter[str] = Counter()
        for spec in permitted:
            param_keys = " ".join(spec.input_schema.get("properties", {}).keys())
            doc_text = f"{spec.name} {spec.domain} {spec.short_summary} {' '.join(spec.tags)} {param_keys}"
            toks = tokenize(doc_text)
            doc_tokens.append(toks)
            for unique_tok in set(toks):
                df[unique_tok] += 1

        n_docs = len(permitted)
        avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
        k1, b = 1.4, 0.75

        scored: list[tuple[float, ToolSpec]] = []
        for spec, toks in zip(permitted, doc_tokens):
            tf = Counter(toks)
            dl = max(1, len(toks))
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl))))
            if q_lower and q_lower in spec.name.lower():
                score += 5.0
            if score > 0:
                scored.append((round(score, 4), spec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [
            {
                "name": spec.name,
                "domain": spec.domain,
                "short_summary": spec.short_summary,
                "tags": list(spec.tags),
                "score": score,
            }
            for score, spec in scored[: max(1, top_k)]
        ]

    def load_tool_schemas(
        self,
        tool_names: Sequence[str],
        *,
        max_batch: int = 5,
        allowed_tools: set[str] | None = None,
        read_only_only: bool = True,
    ) -> dict[str, Any]:
        """Lazy Schema Loader: return full JSON schemas strictly for permitted requested tools."""
        requested = list(dict.fromkeys(str(n).strip() for n in tool_names if str(n).strip()))
        truncated = requested[max_batch:] if len(requested) > max_batch else []
        batch = requested[: max(1, max_batch)]

        loaded: list[dict[str, Any]] = []
        blocked: list[dict[str, str]] = []
        missing: list[str] = []

        for name in batch:
            spec = self._tools.get(name)
            if spec is None:
                missing.append(name)
                continue
            if read_only_only and (not spec.read_only or spec.risk_level != "read"):
                blocked.append({"name": name, "reason": "mutating/non-readonly tool blocked by policy"})
                continue
            if allowed_tools is not None and name not in allowed_tools:
                blocked.append({"name": name, "reason": "tool not permitted for current agent role"})
                continue
            loaded.append(spec.to_mcp_schema())

        return {
            "loaded": loaded,
            "blocked": blocked,
            "missing": missing,
            "truncated": truncated,
        }

    @staticmethod
    def meta_tool_schemas() -> list[dict[str, Any]]:
        """Two tiny meta-tools that replace dumping dozens/hundreds of schemas into context."""
        return [
            {
                "name": "search_tools",
                "description": "Search the tool catalog by natural language intent or domain to discover relevant tools.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Intent or keyword query"},
                        "domain": {"type": "string", "description": "Optional domain filter"},
                        "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "load_tool_schemas",
                "description": "Lazily load full JSON input schemas for up to 5 specific tools before calling them.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tool_names": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 5,
                        }
                    },
                    "required": ["tool_names"],
                },
            },
        ]

    def estimate_context_savings(
        self,
        loaded_tool_names: Sequence[str],
        *,
        allowed_tools: set[str] | None = None,
        read_only_only: bool = True,
    ) -> dict[str, Any]:
        """Measure prompt character/token savings of Progressive Disclosure vs eager full injection."""
        permitted = self._permitted_tools(allowed_tools=allowed_tools, read_only_only=read_only_only)
        full_payload = json.dumps([s.to_mcp_schema() for s in permitted], ensure_ascii=False)
        compact_index = self.render_compact_index(allowed_tools=allowed_tools, read_only_only=read_only_only)
        loaded_res = self.load_tool_schemas(
            loaded_tool_names,
            allowed_tools=allowed_tools,
            read_only_only=read_only_only,
        )
        progressive_payload = (
            compact_index
            + "\n"
            + json.dumps(self.meta_tool_schemas(), ensure_ascii=False)
            + "\n"
            + json.dumps(loaded_res["loaded"], ensure_ascii=False)
        )
        full_chars = len(full_payload)
        prog_chars = len(progressive_payload)
        reduction_pct = round((1.0 - prog_chars / max(1, full_chars)) * 100.0, 2)
        return {
            "total_permitted_tools": len(permitted),
            "loaded_tools_count": len(loaded_res["loaded"]),
            "full_injection_chars": full_chars,
            "progressive_chars": prog_chars,
            "reduction_pct": reduction_pct,
        }


def build_default_kb_tool_registry() -> ProgressiveToolRegistry:
    """Create a registry pre-populated with the standard read-only KB MCP tools."""
    return ProgressiveToolRegistry(
        [
            ToolSpec(
                name="get_brand_boundaries",
                domain="knowledge_base",
                short_summary="Read official brand tone, approved claims, and compliance redlines.",
                tags=("brand", "redline", "compliance", "边界", "红线"),
                input_schema={"type": "object", "properties": {"brand_code": {"type": "string"}}},
            ),
            ToolSpec(
                name="list_wiki_pages",
                domain="knowledge_base",
                short_summary="List available verified Wiki page slugs and titles for a brand.",
                tags=("wiki", "index", "目录"),
                input_schema={"type": "object", "properties": {"brand_code": {"type": "string"}}},
            ),
            ToolSpec(
                name="read_wiki_page",
                domain="knowledge_base",
                short_summary="Read a curated Wiki page with verified exact identifiers.",
                tags=("wiki", "read", "详情"),
                input_schema={
                    "type": "object",
                    "properties": {"slug": {"type": "string"}, "brand_code": {"type": "string"}},
                    "required": ["slug"],
                },
            ),
            ToolSpec(
                name="search_brand_facts",
                domain="knowledge_base",
                short_summary="Run Exact-ID guarded search over verified brand facts and specs.",
                tags=("search", "rag", "facts", "sku", "certificate", "检索", "事实"),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="check_redlines",
                domain="compliance",
                short_summary="Deterministically scan a draft against brand compliance redline regexes.",
                tags=("redline", "audit", "compliance", "合规", "红线"),
                input_schema={
                    "type": "object",
                    "properties": {"draft": {"type": "string"}},
                    "required": ["draft"],
                },
            ),
        ]
    )
