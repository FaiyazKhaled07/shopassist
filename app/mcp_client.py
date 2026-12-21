"""
Connect to the ShopNest MCP server and turn its tools into LangChain tools.

The MCP adapter gives us async-only tools. Our agent runs synchronously,
so we wrap each one in a small sync function.

Test (with the MCP server running in another terminal):
    python -m app.mcp_client
"""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

MCP_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp")


def _run_sync(coroutine):
    """Run async code from sync code.
    asyncio.run() fails if an event loop is already running in this thread
    (for example during FastAPI startup), so in that case use a helper thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)  # no loop running: the simple way works
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


def _make_sync(mcp_tool):
    def run(**kwargs):
        return _run_sync(mcp_tool.ainvoke(kwargs))

    return StructuredTool.from_function(
        func=run,
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=mcp_tool.args_schema,
    )


def load_mcp_tools() -> list:
    """Ask the MCP server which tools it offers, and wrap them for the agent."""
    client = MultiServerMCPClient(
        {"shopnest": {"url": MCP_URL, "transport": "streamable_http"}}
    )
    mcp_tools = _run_sync(client.get_tools())
    return [_make_sync(t) for t in mcp_tools]


if __name__ == "__main__":
    tools = load_mcp_tools()
    print(f"Connected to MCP server at {MCP_URL}")
    print("Tools offered by the server:", [t.name for t in tools])
    lookup = next(t for t in tools if t.name == "lookup_order")
    print("\nlookup_order(1044) via MCP ->", lookup.invoke({"order_id": 1044}))