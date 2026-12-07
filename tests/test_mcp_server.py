"""Tests for FastMCP server registration and scoped MCP tool client."""

import pytest

from writer_agent.mcp_kb.server import ScopedMCPToolClient, create_scoped_mcp_server


def test_fastmcp_server_registers_all_scoped_tools():
    server = create_scoped_mcp_server(tenant_id="t1", brand_code="luma_brew")
    assert server.name == "verifiable-kb-luma_brew"


def test_scoped_mcp_tool_client_executes_and_prevents_brand_override():
    client = ScopedMCPToolClient(tenant_id="t1", brand_code="luma_brew")
    boundaries = client.call_tool("get_brand_boundaries")
    assert boundaries["brand_code"] == "luma_brew"

    pages = client.call_tool("list_wiki_pages")["pages"]
    assert any(p["slug"] == "products" for p in pages)

    wiki = client.call_tool("read_wiki_page", {"slug": "products"})
    assert "LB-CB-01" in wiki["exact_ids"]

    # Attempted LLM prompt-injection brand override is strictly rejected
    with pytest.raises(PermissionError, match="Scope guard blocked"):
        client.call_tool("search_brand_facts", {"query": "GPU", "brand_code": "nebula_cloud"})
