"""Read-only Streamable HTTP MCP knowledge-base adapter.

The adapter deliberately keeps the network boundary small.  Only the known
read-only MCP tools can cross it, and the scoped client applies the same
brand-pinning and redline checks as the local MCP client.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable

import httpx

from writer_agent.config import settings
from writer_agent.mcp_kb.dedup import ToolCallDedupCache, canonical_tool_key
from writer_agent.mcp_kb.retrieval_guard import extract_exact_ids

RETRYABLE_HTTP_STATUS = frozenset({429, 502, 503, 504})


REMOTE_READONLY_TOOLS = frozenset(
    {
        "list_clients",
        "get_client_summary",
        "search_rag",
        "query_kg",
        "get_brand_boundaries",
        "list_wiki_pages",
        "read_wiki_page",
        "search_brand_facts",
        "search_wiki_pages",
    }
)

# These rules are intentionally independent of any particular remote client.
DEFAULT_UNIVERSAL_REDLINES = [
    {"pattern": r"100%\s*零宕机|绝对零故障|永不宕机", "reason": "不得承诺绝对可用性"},
    {"pattern": r"全行业第一|国内第一|绝对领先", "reason": "不得使用未经证实的绝对领先表述"},
    {"pattern": r"永久免费", "reason": "不得承诺永久免费"},
    {"pattern": r"燃脂减肥|医疗功效", "reason": "不得作出医疗或减肥功效宣称"},
]


def _json_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None:
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


class RemoteMCPTransport:
    """Synchronous JSON-RPC transport for Streamable HTTP MCP servers."""

    def __init__(
        self,
        url: str,
        api_key: str = "",
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
        max_retries: int = 2,
        backoff_base_s: float = 0.15,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.timeout = timeout
        self.http_client = http_client or httpx.Client(timeout=timeout, trust_env=False)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self._sleep = sleep_fn
        self._session_id: str | None = None
        self._request_id = 0
        self._initialized = False
        self._lock = threading.RLock()
        self.retry_count = 0

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def close(self) -> None:
        self.http_client.close()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-Internal-Key"] = self.api_key
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _parse_response(self, response: httpx.Response, request_id: int | None) -> dict[str, Any] | None:
        response.raise_for_status()
        session_id = response.headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id

        content_type = response.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            candidates: list[dict[str, Any]] = []
            for line in response.text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    candidates.append(value)
            if request_id is None:
                return candidates[-1] if candidates else None
            for value in candidates:
                if value.get("id") == request_id:
                    return value
            return candidates[-1] if candidates else None

        if not response.text.strip():
            return None
        value = response.json()
        return value if isinstance(value, dict) else None

    def _post(self, payload: dict[str, Any], request_id: int | None) -> dict[str, Any] | None:
        """Send JSON-RPC POST with bounded exponential backoff strictly for transient errors."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.http_client.post(self.url, headers=self._headers(), json=payload)
                if response.status_code in RETRYABLE_HTTP_STATUS and attempt < self.max_retries:
                    self.retry_count += 1
                    self._sleep(self.backoff_base_s * (2**attempt))
                    continue
                return self._parse_response(response, request_id)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                self.retry_count += 1
                self._sleep(self.backoff_base_s * (2**attempt))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Remote MCP POST failed unexpectedly")

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._request_id += 1
        request_id = self._request_id
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "verifiable-writer-agent", "version": "0.2.0"},
                },
            },
            request_id,
        )
        if response and response.get("error"):
            raise RuntimeError(str(response["error"]))
        self._initialized = True
        # Notifications have no JSON-RPC id and servers normally answer 202/204.
        self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            None,
        )

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._ensure_initialized()
            self._request_id += 1
            request_id = self._request_id
            response = self._post(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}},
                request_id,
            )
        if response is None:
            return {}
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        result = response.get("result", response)
        return result if isinstance(result, dict) else {"value": result}

    def list_tools(self) -> list[str]:
        result = self._call("tools/list")
        tools = result.get("tools", [])
        names: list[str] = []
        for item in tools if isinstance(tools, list) else []:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
        return names

    def call_tool_raw(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in REMOTE_READONLY_TOOLS:
            raise PermissionError(f"Remote mutating/unauthorized tool blocked: {name}")
        result = self._call("tools/call", {"name": name, "arguments": dict(arguments)})
        content = result.get("content")
        if isinstance(content, list):
            texts = [str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type", "text") == "text"]
            if texts:
                return "\n".join(texts)
        if "structuredContent" in result:
            return json.dumps(result["structuredContent"], ensure_ascii=False)
        if "value" in result:
            value = result["value"]
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return json.dumps(result, ensure_ascii=False)


class RemoteMCPKnowledgeStore:
    """KnowledgeBaseStore-compatible facade over a read-only MCP server."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        dialect: str | None = None,
        timeout: float | None = None,
        http_client: httpx.Client | None = None,
        transport: RemoteMCPTransport | None = None,
    ) -> None:
        self.transport = transport or RemoteMCPTransport(
            url or settings.remote_mcp_url,
            api_key if api_key is not None else settings.remote_mcp_api_key,
            timeout if timeout is not None else settings.remote_mcp_timeout,
            http_client=http_client,
        )
        requested = (dialect or settings.remote_mcp_dialect or "auto").lower()
        if requested not in {"auto", "standard", "doc2geo"}:
            raise ValueError(f"Unsupported remote MCP dialect: {requested}")
        self.dialect = requested
        self._tool_names: list[str] | None = None
        if requested == "auto":
            self._tool_names = self.transport.list_tools()
            self.dialect = "doc2geo" if "search_rag" in self._tool_names else "standard"

    def list_brands(self) -> list[dict[str, Any]]:
        if self.dialect == "doc2geo":
            payload = _json_value(self.transport.call_tool_raw("list_clients", {}))
            items = payload.get("clients", payload) if isinstance(payload, dict) else payload
            if isinstance(items, dict):
                items = items.get("items", [])
            return [
                {
                    "brand_code": str(item.get("client_id", item.get("brand_code", ""))),
                    "brand_name": str(item.get("client_id", item.get("brand_name", ""))),
                    "industry": "Remote Knowledge Graph + RAG",
                    "target_audience": "",
                    "tone": "专业、客观、严格有据可查",
                    "wiki_count": 1,
                    "chunk_count": int(item.get("entity_count", 0) or 0),
                    "redlines": list(DEFAULT_UNIVERSAL_REDLINES),
                    "approved_claims": [],
                }
                for item in items or []
                if isinstance(item, dict) and item.get("client_id", item.get("brand_code"))
            ]

        # Standard servers commonly expose list_clients as a discovery aid.
        try:
            payload = _json_value(self.transport.call_tool_raw("list_clients", {}))
        except Exception:  # noqa: BLE001
            return []
        items = payload.get("clients", payload) if isinstance(payload, dict) else payload
        if isinstance(items, dict):
            items = items.get("items", [])
        return [dict(item) for item in items or [] if isinstance(item, dict)]

    def get_brand(self, brand_code: str) -> dict[str, Any]:
        brands = self.list_brands()
        for brand in brands:
            if brand.get("brand_code") == brand_code:
                return brand
        if self.dialect == "doc2geo":
            raise KeyError(f"Unknown brand_code: {brand_code}")
        return {
            "brand_code": brand_code,
            "brand_name": brand_code,
            "industry": "Remote Knowledge Base",
            "target_audience": "",
            "tone": "专业、客观、严格有据可查",
            "wiki_count": 0,
            "chunk_count": 0,
            "boundaries": {
                "brand_code": brand_code,
                "brand_name": brand_code,
                "industry": "Remote Knowledge Base",
                "target_audience": "",
                "tone": "专业、客观、严格有据可查",
                "approved_claims": [],
                "redlines": list(DEFAULT_UNIVERSAL_REDLINES),
            },
        }


class _RemoteAccess:
    def __init__(self, client: "RemoteScopedMCPToolClient") -> None:
        self.client = client
        self.bound_brand_code = client.bound_brand_code

    def check_redlines(self, text: str) -> list[dict[str, str]]:
        violations: list[dict[str, str]] = []
        for rule in DEFAULT_UNIVERSAL_REDLINES:
            match = re.search(rule["pattern"], text or "", flags=re.IGNORECASE)
            if match:
                violations.append({"matched_text": match.group(0), **rule})
        return violations


class RemoteScopedMCPToolClient:
    """Scoped remote equivalent of :class:`ScopedMCPToolClient`."""

    TOOL_NAMES = ("get_brand_boundaries", "list_wiki_pages", "read_wiki_page", "search_brand_facts", "check_redlines")

    def __init__(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        store: RemoteMCPKnowledgeStore,
        allowed_tools: set[str] | None = None,
        dedup_cache: ToolCallDedupCache | None = None,
        enable_dedup: bool = True,
    ) -> None:
        self.tenant_id = tenant_id
        self.bound_brand_code = brand_code
        self.store = store
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.enable_dedup = enable_dedup
        self.dedup_cache = dedup_cache if dedup_cache is not None else (ToolCallDedupCache() if enable_dedup else None)
        self.access = _RemoteAccess(self)
        self.call_log: list[dict[str, Any]] = []

    def _assert_scope(self, arguments: dict[str, Any]) -> None:
        for key in ("brand_code", "customer_code", "client_id"):
            requested = arguments.get(key)
            if requested is not None and str(requested).strip() != self.bound_brand_code:
                raise PermissionError(
                    "Scope guard blocked cross-brand override: "
                    f"requested '{requested}', bound strictly to '{self.bound_brand_code}'."
                )

    def _remote_summary(self) -> dict[str, Any]:
        raw = _json_value(self.store.transport.call_tool_raw("get_client_summary", {"client_id": self.bound_brand_code}))
        summary = raw.get("summary", raw) if isinstance(raw, dict) else {}
        return summary if isinstance(summary, dict) else {}

    def _compact_summary(self, summary: dict[str, Any]) -> dict[str, Any]:
        """Keep remote KG summaries bounded so large graphs never bloat prompt tokens."""
        compact = {
            "client_id": summary.get("client_id", self.bound_brand_code),
            "version": summary.get("version", ""),
            "node_count": summary.get("node_count", 0),
            "edge_count": summary.get("edge_count", 0),
            "fact_count": summary.get("fact_count", 0),
            "entities": list(summary.get("entities", []))[:25],
            "topics": list(summary.get("topics", []))[:20],
            "documents": list(summary.get("documents", []))[:15],
        }
        return compact

    def _boundaries(self) -> dict[str, Any]:
        summary = self._compact_summary(self._remote_summary())
        return {
            "brand_code": self.bound_brand_code,
            "brand_name": self.bound_brand_code,
            "industry": "Remote Knowledge Graph + RAG",
            "target_audience": "",
            "tone": "专业、客观、严格有据可查",
            "approved_claims": [],
            "redlines": list(DEFAULT_UNIVERSAL_REDLINES),
            "remote_summary": summary,
        }

    def _standard_call(self, name: str, args: dict[str, Any]) -> Any:
        pinned = dict(args)
        pinned["customer_code"] = self.bound_brand_code
        return _json_value(self.store.transport.call_tool_raw(name, pinned))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise PermissionError(f"Tool '{name}' is not allowed for this agent")
        args = dict(arguments or {})
        self._assert_scope(args)

        cache_key = None
        if self.enable_dedup and self.dedup_cache is not None and name != "check_redlines":
            cache_key = canonical_tool_key(
                tenant_id=self.tenant_id,
                brand_code=self.bound_brand_code,
                tool_name=name,
                arguments=args,
            )
            found, cached = self.dedup_cache.lookup(cache_key)
            if found:
                self.call_log.append(
                    {"tool": name, "args": args, "brand_code": self.bound_brand_code, "cache_hit": True}
                )
                return cached

        if name == "check_redlines":
            result: Any = self.access.check_redlines(str(args.get("draft", "")))
        elif self.store.dialect == "doc2geo":
            if name == "get_brand_boundaries":
                result = self._boundaries()
            elif name == "list_wiki_pages":
                result = {"pages": [{"slug": "client_summary", "title": f"{self.bound_brand_code} 远程知识图谱与文档目录"}]}
            elif name == "read_wiki_page":
                summary = self._compact_summary(self._remote_summary())
                content = (
                    f"# {self.bound_brand_code} 远程知识图谱与文档目录\n\n"
                    f"实体样本：{json.dumps(summary.get('entities', []), ensure_ascii=False)}\n"
                    f"主题：{json.dumps(summary.get('topics', []), ensure_ascii=False)}\n"
                    f"文档样本：{json.dumps(summary.get('documents', []), ensure_ascii=False)}"
                )[:4000]
                result = {"brand_code": self.bound_brand_code, "slug": args.get("slug", "client_summary"), "title": f"{self.bound_brand_code} 远程知识图谱与文档目录", "content": content, "exact_ids": extract_exact_ids(content)}
            elif name == "search_brand_facts":
                query = str(args.get("query", ""))
                top_k = int(args.get("top_k", 5))
                payload = _json_value(self.store.transport.call_tool_raw("search_rag", {"client_id": self.bound_brand_code, "query": query, "top_k": top_k}))
                raw_hits = payload.get("results", payload.get("hits", [])) if isinstance(payload, dict) else []
                query_ids = extract_exact_ids(query)
                hits: list[dict[str, Any]] = []
                matched: set[str] = set()
                near_miss: list[str] = []
                for idx, item in enumerate(raw_hits[:top_k] if isinstance(raw_hits, list) else []):
                    item = item if isinstance(item, dict) else {"value": item}
                    content = str(item.get("content", item.get("value", "")))
                    title = str(item.get("title", item.get("subject", item.get("field", "Remote fact"))))
                    ids = extract_exact_ids(" ".join([content, title, str(item.get("id", "")), str(item.get("entity_id", ""))]))
                    exact_hits = [qid for qid in query_ids if qid in ids]
                    matched.update(exact_hits)
                    for rid in ids:
                        for qid in query_ids:
                            if rid != qid and rid.rsplit("-", 1)[0] == qid.rsplit("-", 1)[0] and rid not in near_miss:
                                near_miss.append(rid)
                    hits.append({"chunk_id": str(item.get("id", item.get("entity_id", f"{self.bound_brand_code}:remote:{idx + 1}"))), "source_type": "remote", "doc_slug": str(item.get("doc_slug", "remote")), "title": title, "score": float(item.get("score", 0.0) or 0.0), "exact_id_hits": exact_hits, "near_miss_ids": [rid for rid in ids if rid not in exact_hits], "content": content})
                diagnostics = {"query_exact_ids": query_ids, "matched_exact_ids": sorted(matched), "missing_exact_ids": [qid for qid in query_ids if qid not in matched], "near_miss_warnings": [f"Remote result contains sibling ID '{rid}' instead of requested identifier" for rid in near_miss], "candidate_chunks": len(hits)}
                result = {"brand_code": self.bound_brand_code, "query": query, "diagnostics": diagnostics, "hits": hits}
            else:
                raise ValueError(f"Unknown MCP tool: {name}")
        else:
            remote_name = name
            result = self._standard_call(remote_name, args)
            if name == "list_wiki_pages" and isinstance(result, list):
                result = {"pages": result}
        if cache_key is not None and self.dedup_cache is not None:
            self.dedup_cache.store(cache_key, result)
        self.call_log.append(
            {"tool": name, "args": args, "brand_code": self.bound_brand_code, "cache_hit": False}
        )
        return result

