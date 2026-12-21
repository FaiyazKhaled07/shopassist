"""The agent graph: routing, human approval, and that nothing is written before approval."""

from langchain_core.messages import AIMessage

from app import store
from app.agent import build_graph, resume_with_decision, send_message
from tests.conftest import tool_call

REFUND_CALL = tool_call("create_refund_request", {"order_id": 1042, "reason": "damaged"})


def test_plain_question_finishes_without_tools(scripted_llm):
    app = build_graph(llm=scripted_llm([AIMessage(content="Please share your order number.")]))
    result = send_message(app, "t1", "Where is my order?", verbose=False)
    assert result["reply"] == "Please share your order number."
    assert result["approval_request"] is None


def test_tool_result_goes_back_to_the_llm(scripted_llm):
    app = build_graph(llm=scripted_llm([
        tool_call("lookup_order", {"order_id": 1044}),
        AIMessage(content="It is on the way to Sylhet."),
    ]))
    send_message(app, "t1", "Where is 1044?", verbose=False)
    messages = app.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    tool_messages = [m for m in messages if m.type == "tool"]
    assert tool_messages and "Smart Watch" in tool_messages[0].content


def test_refund_pauses_and_writes_nothing_before_approval(scripted_llm):
    app = build_graph(llm=scripted_llm([REFUND_CALL, AIMessage(content="Approved.")]))
    result = send_message(app, "t1", "1042 arrived damaged", verbose=False)
    assert result["approval_request"]["order_id"] == 1042
    assert result["approval_request"]["amount_bdt"] == 2500
    assert store.list_refund_requests() == []          # nothing paid or recorded yet


def test_approval_records_the_decision_and_resumes(scripted_llm):
    app = build_graph(llm=scripted_llm([REFUND_CALL, AIMessage(content="Your refund was approved.")]))
    send_message(app, "t1", "1042 arrived damaged", verbose=False)
    result = resume_with_decision(app, "t1", approved=True, note="Photo checked", verbose=False)
    assert result["reply"] == "Your refund was approved."
    [refund] = store.list_refund_requests()
    assert refund["status"] == "approved" and refund["review_note"] == "Photo checked"


def test_rejection_is_recorded(scripted_llm):
    app = build_graph(llm=scripted_llm([REFUND_CALL, AIMessage(content="Rejected.")]))
    send_message(app, "t1", "1042 arrived damaged", verbose=False)
    resume_with_decision(app, "t1", approved=False, note="No damage visible", verbose=False)
    assert store.list_refund_requests()[0]["status"] == "rejected"


def test_ineligible_refund_skips_the_human(scripted_llm):
    app = build_graph(llm=scripted_llm([
        tool_call("create_refund_request", {"order_id": 1043, "reason": "damaged"}),
        AIMessage(content="Sorry, that is outside the 7-day window."),
    ]))
    result = send_message(app, "t1", "1043 is broken", verbose=False)
    assert result["approval_request"] is None
    assert store.list_refund_requests() == []