"""
ShopNest MCP server.

MCP (Model Context Protocol) is a standard way to expose tools and data
to ANY AI agent or app (LangGraph, Claude Desktop, IDEs, ...), the same
way a REST API exposes data to any web app.

This server exposes the READ-ONLY store tools from app/tools.py
(one source of truth: the same functions, descriptions and arguments).
Refund decisions are deliberately NOT exposed: anything that moves money
stays behind the agent's human-approval step.

Run it (keep this terminal open):
    python -m app.mcp_server

It listens on http://127.0.0.1:8001/mcp
"""

from mcp.server.fastmcp import FastMCP

from app.rag import get_embeddings
from app.tools import check_refund_eligibility, lookup_order, search_policy_documents

READ_ONLY_TOOLS = [lookup_order, check_refund_eligibility, search_policy_documents]

mcp = FastMCP("shopnest-store", host="127.0.0.1", port=8001)

for tool in READ_ONLY_TOOLS:
    # tool.func is the original Python function behind the LangChain tool
    mcp.add_tool(tool.func, name=tool.name, description=tool.description)


if __name__ == "__main__":
    print("Loading embedding model...")
    get_embeddings()  # load once at startup, not on the first customer question
    print("ShopNest MCP server running at http://127.0.0.1:8001/mcp (Ctrl+C to stop)")
    mcp.run(transport="streamable-http")