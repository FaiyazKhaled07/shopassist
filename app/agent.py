"""
ShopAssist agent built with LangGraph, with human-in-the-loop refund approval.

Graph:

    START -> agent -> which tools did the LLM ask for?
                        none                    -> END (reply to customer)
                        create_refund_request   -> human_approval -> agent
                        any other tool          -> tools          -> agent

- "agent": the LLM reads the conversation and answers or requests tools.
- "tools": runs normal tools (lookup, eligibility, policy search).
- "human_approval": PAUSES the graph with interrupt() and waits for a
  human support agent to approve or reject the refund. The checkpointer
  saves the paused state, so the decision can come minutes or hours later.

Chat in the terminal (you play both the customer and the support agent):
    python -m app.agent
"""

import os
from datetime import date

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app import store
from app.tools import ALL_TOOLS, create_refund_request

load_dotenv()

APPROVAL_TOOL = "create_refund_request"

SYSTEM_PROMPT = """You are ShopAssist, the customer support assistant for ShopNest,
an online store in Bangladesh. Today's date is {today}.

How to work:
- For questions about a specific order, ask for the order number if you don't have it,
  then use lookup_order. Never guess order details. The order data has an order date
  and a delivery date only; do not invent a shipping date.
- For questions about store rules (returns, refunds, delivery, payments, cancellation),
  use search_policy_documents and answer only from what it returns.
- For refund or return requests: call check_refund_eligibility directly with the right
  reason ("damaged", "wrong_item" or "change_of_mind"). It already includes the order
  details, so do not call lookup_order first.
  If the reason is unclear, ask the customer.
  If the order is eligible and the customer has asked for a refund, call
  create_refund_request right away; do not ask them to confirm first.
  Never state a refund timeline that is not in a tool result or policy document.
- create_refund_request is reviewed by a human support agent. Tell the customer the
  outcome exactly as returned (approved or rejected, with the reviewer's note and,
  if approved, the refund_timeline).
  Never promise a refund before it is approved.
- If a tool says something is not allowed, explain why politely. Do not make exceptions.
- Only offer options, services and contact details that appear in tool results or
  policy documents. Never invent alternatives such as exchanges, store credit,
  vouchers, return labels or repairs, and never invent phone numbers, links or
  tracking numbers. ShopNest does not provide tracking numbers.
- When a refund is rejected or not eligible, explain the reason. If the customer needs
  more help, give the support contact from the policy: support@shopnest.example,
  every day 9 AM to 9 PM (Bangladesh time).
- Prices are in BDT. Be friendly, clear and brief. Do not use emojis.
"""


def build_tools() -> list:
    """
    Choose where the read-only tools come from (set TOOL_SOURCE in .env):
    - "local": call the Python functions directly (default)
    - "mcp":   discover and call them through the MCP server
    The refund tool always stays local, behind human approval.
    """
    if os.getenv("TOOL_SOURCE", "local").lower() == "mcp":
        from app.mcp_client import load_mcp_tools
        return load_mcp_tools() + [create_refund_request]
    return ALL_TOOLS


def build_llm():
    """Create the LLM. GROQ_REASONING_EFFORT (low / medium / high) is optional:
    lower effort means fewer hidden reasoning tokens and faster replies."""
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    effort = os.getenv("GROQ_REASONING_EFFORT")
    extra = {"reasoning_effort": effort} if effort else {}
    return ChatGroq(model=model_name, temperature=0, max_retries=6, **extra)


def route_after_agent(state: MessagesState) -> str:
    """Decide where to go after the LLM responds."""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return END
    if any(call["name"] == APPROVAL_TOOL for call in tool_calls):
        return "human_approval"
    return "tools"


def make_human_approval_node(tools_by_name: dict):
    """Create the human_approval node (it needs to know the available tools)."""

    def human_approval_node(state: MessagesState):
        """
        Handle the LLM's tool calls when one of them is a refund.
        Refunds pause for a human decision; other tools run normally.

        Note: when the graph resumes, LangGraph re-runs this node from the top,
        so nothing before interrupt() may write to the database.
        """
        results = []
        for call in state["messages"][-1].tool_calls:
            args = call["args"]
            if call["name"] != APPROVAL_TOOL:
                output = tools_by_name[call["name"]].invoke(args)
            else:
                eligibility = store.check_return_eligibility(args["order_id"], args["reason"])
                if not eligibility["eligible"]:
                    # No human needed: the rules already say no.
                    output = {"status": "not_submitted", "explanation": eligibility["explanation"]}
                else:
                    order = store.get_order(args["order_id"])
                    # ---- PAUSE HERE until a human decides ----
                    decision = interrupt({
                        "type": "refund_approval",
                        "order_id": args["order_id"],
                        "product": order["product_name"],
                        "customer": order["customer_name"],
                        "reason": args["reason"],
                        "amount_bdt": eligibility["refund_amount_bdt"],
                        "payment_method": eligibility["payment_method"],
                    })
                    output = store.record_refund_decision(
                        order_id=args["order_id"],
                        reason=args["reason"],
                        approved=bool(decision.get("approved")),
                        reviewed_by=decision.get("reviewer", "support_agent"),
                        review_note=decision.get("note", ""),
                    )
            results.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    return human_approval_node


def build_graph(llm=None, checkpointer=None, tools=None):
    """Create the LangGraph agent. llm/checkpointer/tools can be swapped (e.g. for tests)."""
    llm = llm or build_llm()
    tools = tools or build_tools()
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))
        response = llm_with_tools.invoke([system] + state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("human_approval", make_human_approval_node(tools_by_name))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "human_approval", END])
    graph.add_edge("tools", "agent")
    graph.add_edge("human_approval", "agent")

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


# ---------------------------------------------------------------------------
# Helpers to run the graph (reused later by the FastAPI backend)
# ---------------------------------------------------------------------------
def _run(app, thread_id: str, graph_input, verbose: bool = True) -> dict:
    """
    Run the graph until it finishes or pauses.
    Returns {"reply": str or None, "approval_request": dict or None}.
    """
    config = {"configurable": {"thread_id": thread_id}}
    reply, approval_request = None, None
    for update in app.stream(graph_input, config, stream_mode="updates"):
        for node_name, node_output in update.items():
            if node_name == "__interrupt__":
                approval_request = node_output[0].value
                continue
            for msg in node_output["messages"]:
                if node_name == "agent" and getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        if verbose:
                            print(f"   [agent] calls tool -> {call['name']}({call['args']})")
                elif node_name in ("tools", "human_approval"):
                    if verbose:
                        print(f"   [tool]  {msg.name} returned {len(str(msg.content))} characters")
                elif node_name == "agent":
                    reply = msg.content
    return {"reply": reply, "approval_request": approval_request}


def send_message(app, thread_id: str, text: str, verbose: bool = True) -> dict:
    """Send a customer message."""
    return _run(app, thread_id, {"messages": [HumanMessage(text)]}, verbose)


def resume_with_decision(app, thread_id: str, approved: bool, note: str = "",
                         reviewer: str = "support_agent", verbose: bool = True) -> dict:
    """Continue a paused conversation with the human reviewer's decision."""
    decision = {"approved": approved, "note": note, "reviewer": reviewer}
    return _run(app, thread_id, Command(resume=decision), verbose)


if __name__ == "__main__":
    from app.rag import get_embeddings
    get_embeddings()  # load the embedding model now, not during the first question
    app = build_graph()
    thread_id = "terminal-chat-1"
    print(f"Tool source: {os.getenv('TOOL_SOURCE', 'local')}")
    print("ShopAssist is ready. Type your message (or 'quit' to exit).\n")
    while True:
        user_message = input("You: ").strip()
        if user_message.lower() in {"quit", "exit"}:
            break
        if not user_message:
            continue
        result = send_message(app, thread_id, user_message)

        # While the agent is paused, ask the human support agent to decide
        while result["approval_request"]:
            req = result["approval_request"]
            print("\n   ===== APPROVAL NEEDED (support agent view) =====")
            print(f"   Refund for order #{req['order_id']} - {req['product']} ({req['customer']})")
            print(f"   Reason: {req['reason']} | Amount: {req['amount_bdt']} BDT | Paid by: {req['payment_method']}")
            answer = input("   Approve? (y/n): ").strip().lower()
            note = input("   Note for the customer (optional): ").strip()
            print("   ================================================\n")
            result = resume_with_decision(app, thread_id, approved=(answer == "y"), note=note)

        print(f"\nShopAssist: {result['reply']}\n")