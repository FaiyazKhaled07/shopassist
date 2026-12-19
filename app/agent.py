"""
ShopAssist agent built with LangGraph.

The graph has two nodes and a loop:

    START -> agent -> (LLM asked for a tool?)
                         yes -> tools -> back to agent
                         no  -> END (the agent's message is the reply)

- "agent" node: the LLM reads the conversation and either answers
  or asks to call one or more tools.
- "tools" node: runs the requested tools and adds their results
  to the conversation, then goes back to the agent.

A checkpointer saves the conversation per thread_id, so the agent
remembers earlier messages in the same chat.

Chat with it in the terminal:
    python -m app.agent
"""

import os
from datetime import date

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.tools import ALL_TOOLS

load_dotenv()

SYSTEM_PROMPT = """You are ShopAssist, the customer support assistant for ShopNest,
an online store in Bangladesh. Today's date is {today}.

How to work:
- For questions about a specific order, ask for the order number if you don't have it,
  then use lookup_order. Never guess order details.
- For questions about store rules (returns, refunds, delivery, payments, cancellation),
  use search_policy_documents and answer only from what it returns.
- For refund or return requests: first use lookup_order, then check_refund_eligibility
  with the right reason ("damaged", "wrong_item" or "change_of_mind").
  If the reason is unclear, ask the customer.
  Only call create_refund_request if the order is eligible AND the customer wants a refund.
- Refunds are approved by a human support agent. Never say a refund is complete or paid;
  say it has been submitted for approval.
- If a tool says something is not allowed, explain why politely. Do not make exceptions.
- Prices are in BDT. Be friendly, clear and brief.
"""


def build_llm():
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    return ChatGroq(model=model_name, temperature=0)


def build_graph(llm=None, checkpointer=None):
    """Create the LangGraph agent. llm/checkpointer can be swapped (e.g. for tests)."""
    llm = llm or build_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)  # tell the LLM which tools exist

    def agent_node(state: MessagesState):
        system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))
        response = llm_with_tools.invoke([system] + state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))

    graph.add_edge(START, "agent")
    # tools_condition: if the LLM requested tool calls -> "tools", otherwise -> END
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def chat_turn(app, thread_id: str, user_message: str) -> str:
    """Send one customer message, print each step the agent takes, return the reply."""
    config = {"configurable": {"thread_id": thread_id}}
    final_reply = ""
    for update in app.stream(
        {"messages": [HumanMessage(user_message)]}, config, stream_mode="updates"
    ):
        for node_name, node_output in update.items():
            for msg in node_output["messages"]:
                if node_name == "agent" and getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        print(f"   [agent] calls tool -> {call['name']}({call['args']})")
                elif node_name == "tools":
                    print(f"   [tool]  {msg.name} returned {len(str(msg.content))} characters")
                elif node_name == "agent":
                    final_reply = msg.content
    return final_reply


if __name__ == "__main__":
    app = build_graph()
    thread_id = "terminal-chat-1"
    print("ShopAssist is ready. Type your message (or 'quit' to exit).\n")
    while True:
        user_message = input("You: ").strip()
        if user_message.lower() in {"quit", "exit"}:
            break
        if not user_message:
            continue
        reply = chat_turn(app, thread_id, user_message)
        print(f"\nShopAssist: {reply}\n")