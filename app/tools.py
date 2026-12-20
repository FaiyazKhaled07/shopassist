"""
Tools the agent (LLM) can call.

Each tool is a normal Python function wrapped with @tool.
The LLM reads the function NAME, the DOCSTRING and the ARGUMENT TYPES
to decide when and how to call it, so the docstrings are written for the LLM.

Quick test (no LLM needed):
    python -m app.tools
"""

from langchain_core.tools import tool

from app import store
from app.rag import search_policies



def _order_summary(order: dict) -> dict:
    """Reshape a raw database row so the LLM cannot misread it:
    clear field names, and say explicitly what we do NOT know."""
    in_dhaka = order["delivery_city"] == "Dhaka"
    return {
        "order_id": order["order_id"],
        "customer_name": order["customer_name"],
        "product_name": order["product_name"],
        "category": order["category"],
        "quantity": order["quantity"],
        "total_bdt": order["total_bdt"],
        "payment_method": order["payment_method"],
        "status": order["status"],
        "order_placed_on": order["order_date"],
        "shipped_on": "not recorded",
        "delivered_on": order["delivery_date"] or "not delivered yet",
        "delivery_city": order["delivery_city"],
        "usual_delivery_time": ("2 to 3 days after shipping (inside Dhaka)" if in_dhaka
                                else "3 to 5 days after shipping (outside Dhaka)"),
    }


@tool
def lookup_order(order_id: int) -> dict:
    """Look up a ShopNest order by its order ID (a number like 1042).
    Returns product, category, price, payment method, status
    (processing, shipped, delivered or cancelled) and dates."""
    order = store.get_order(order_id)
    if not order["found"]:
        return order
    return _order_summary(order)


@tool
def check_refund_eligibility(order_id: int, reason: str) -> dict:
    """Check whether an order can be returned and refunded under ShopNest policy.
    reason must be exactly one of: "damaged", "wrong_item", "change_of_mind".
    Always call this before creating a refund request.
    Also returns the order details, so you do NOT need lookup_order first.
    Returns eligible (true/false), the refund amount in BDT if eligible,
    an explanation, and the order."""
    result = store.check_return_eligibility(order_id, reason)
    order = store.get_order(order_id)
    if order["found"]:
        result = {**result, "order": _order_summary(order)}
    return result


@tool
def create_refund_request(order_id: int, reason: str) -> dict:
    """Submit a refund for an order. The request is sent to a human support
    agent, who approves or rejects it; the result tells you their decision.
    reason must be exactly one of: "damaged", "wrong_item", "change_of_mind".
    Only call this after check_refund_eligibility says the order is eligible
    and the customer has asked for a refund."""
    # This body never runs: the agent graph intercepts this tool call,
    # asks a human for approval, and records the decision (see app/agent.py).
    raise RuntimeError("create_refund_request must go through human approval")


@tool
def search_policy_documents(query: str) -> list[dict]:
    """Search ShopNest's policy documents (returns, refunds, delivery,
    payments, cancellations, support hours). Use this for any question
    about store rules. Returns the most relevant policy sections."""
    return [
        {"section": hit["section"], "text": hit["text"]}
        for hit in search_policies(query, k=3)
    ]


ALL_TOOLS = [lookup_order, check_refund_eligibility, create_refund_request, search_policy_documents]


if __name__ == "__main__":
    for t in ALL_TOOLS:
        print(f"Tool: {t.name}")
        print(f"  Arguments the LLM must provide: {list(t.args)}")
    print()
    print("lookup_order(1044) ->", lookup_order.invoke({"order_id": 1044}))
    print()
    print("check_refund_eligibility(1043, damaged) ->",
          check_refund_eligibility.invoke({"order_id": 1043, "reason": "damaged"}))
    print()
    print("search_policy_documents('cancel my order') ->")
    for hit in search_policy_documents.invoke({"query": "cancel my order"}):
        print("   ", hit["section"])