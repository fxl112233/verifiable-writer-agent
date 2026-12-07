"""Real FastMCP server exposing strictly scoped brand knowledge tools.

Can run standalone over MCP stdio:
    python -m writer_agent.mcp_kb.server --brand nebula_cloud --tenant demo_tenant

Also provides `ScopedMCPToolClient` for zero-overhead in-process execution inside FastAPI
while sharing the exact same tool schemas and scope-guard invariants.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ModuleNotFoundError:  # mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServer

from writer_agent.mcp_kb.store import KnowledgeBaseStore, ScopedKnowledgeAccess, default_kb_store


def create_scoped_mcp_server(
    *,
    tenant_id: str,
    brand_code: str,
    store: KnowledgeBaseStore | None = None,
) -> _MCPServer:
    """Create a scoped MCP server instance strictly pinned to one (tenant_id, brand_code)."""
    access = ScopedKnowledgeAccess(
        store or default_kb_store,
        tenant_id=tenant_id,
        bound_brand_code=brand_code,
    )
    mcp = _MCPServer(name=f"verifiable-kb-{brand_code}")

    @mcp.tool()
    def get_brand_boundaries() -> str:
        """Return official brand tone, approved claims, and non-negotiable compliance redlines."""
        return json.dumps(access.get_brand_boundaries(), ensure_ascii=False, indent=2)

    @mcp.tool()
    def list_wiki_pages() -> str:
        """List available curated Wiki pages (slug and title) for the bound brand."""
        return json.dumps(access.list_wiki_pages(), ensure_ascii=False, indent=2)

    @mcp.tool()
    def read_wiki_page(slug: str) -> str:
        """Read the full content and verified exact IDs of a curated brand Wiki page."""
        return json.dumps(access.read_wiki_page(slug), ensure_ascii=False, indent=2)

    @mcp.tool()
    def search_brand_facts(query: str, top_k: int = 5) -> str:
        """Search verified brand documents with exact-ID anti-misattribution Retrieval Guard."""
        return json.dumps(access.search_brand_facts(query, top_k=top_k), ensure_ascii=False, indent=2)

    return mcp


class ScopedMCPToolClient:
    """Executes the exact MCP tool set in-process with server-side scope enforcement."""

    TOOL_NAMES = (
        "get_brand_boundaries",
        "list_wiki_pages",
        "read_wiki_page",
        "search_brand_facts",
    )

    def __init__(
        self,
        *,
        tenant_id: str,
        brand_code: str,
        allowed_brands: set[str] | None = None,
        allowed_tools: set[str] | None = None,
        store: KnowledgeBaseStore | None = None,
    ) -> None:
        self.access = ScopedKnowledgeAccess(
            store or default_kb_store,
            tenant_id=tenant_id,
            bound_brand_code=brand_code,
            allowed_brands=allowed_brands,
        )
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.call_log: list[dict[str, Any]] = []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise PermissionError(f"Tool '{name}' is not allowed for this agent")
        args = dict(arguments or {})
        requested_brand = args.pop("brand_code", None) or args.pop("customer_code", None)

        if name == "get_brand_boundaries":
            result = self.access.get_brand_boundaries(requested_brand=requested_brand)
        elif name == "list_wiki_pages":
            result = {"pages": self.access.list_wiki_pages(requested_brand=requested_brand)}
        elif name == "read_wiki_page":
            result = self.access.read_wiki_page(
                str(args.get("slug", "")),
                requested_brand=requested_brand,
            )
        elif name == "search_brand_facts":
            result = self.access.search_brand_facts(
                str(args.get("query", "")),
                top_k=int(args.get("top_k", 5)),
                requested_brand=requested_brand,
            )
        elif name == "check_redlines":
            result = self.access.check_redlines(str(args.get("draft", "")))
        else:
            raise ValueError(f"Unknown MCP tool: {name}")

        self.call_log.append({"tool": name, "args": args, "brand_code": self.access.bound_brand_code})
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scoped Verifiable KB MCP Server (stdio)")
    parser.add_argument("--tenant", default="demo_tenant")
    parser.add_argument("--brand", required=True)
    args = parser.parse_args()
    server = create_scoped_mcp_server(tenant_id=args.tenant, brand_code=args.brand)
    server.run()


if __name__ == "__main__":
    main()
