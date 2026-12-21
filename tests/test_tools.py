"""Tool outputs are designed for the LLM: clear names, no ambiguous fields."""

from app.tools import ALL_TOOLS, check_refund_eligibility, lookup_order, search_policy_documents


def test_lookup_order_says_what_is_unknown():
    order = lookup_order.invoke({"order_id": 1044})
    assert order["shipped_on"] == "not recorded"          # prevents invented shipping dates
    assert order["order_placed_on"]                       # not the ambiguous "order_date"
    assert "order_date" not in order
    assert order["usual_delivery_time"].startswith("3 to 5 days")  # Sylhet = outside Dhaka


def test_lookup_order_unknown_id():
    assert lookup_order.invoke({"order_id": 9999})["found"] is False


def test_eligibility_includes_order_details():
    result = check_refund_eligibility.invoke({"order_id": 1047, "reason": "change_of_mind"})
    assert result["eligible"] is False
    assert result["order"]["category"] == "Groceries"


def test_policy_search_returns_sections():
    hits = search_policy_documents.invoke({"query": "delivery charge"})
    assert len(hits) == 3
    assert all({"section", "text"} <= hit.keys() for hit in hits)


def test_every_tool_has_a_description_for_the_llm():
    for tool in ALL_TOOLS:
        assert len(tool.description) > 40, tool.name