"""The REST API, with a scripted LLM behind it."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.api as api
from app.agent import build_graph
from tests.conftest import tool_call


@pytest.fixture
def client(scripted_llm, monkeypatch):
    llm = scripted_llm([
        tool_call("create_refund_request", {"order_id": 1042, "reason": "damaged"}),
        AIMessage(content="Your refund was approved."),
    ])
    monkeypatch.setattr(api, "build_graph", lambda: build_graph(llm=llm))
    monkeypatch.setattr(api, "pending_approvals", {})
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_refund_flow_through_the_api(client):
    chat = client.post("/chat", json={"message": "1042 arrived damaged"}).json()
    assert chat["status"] == "pending_approval"
    thread_id = chat["thread_id"]

    # The customer cannot continue while a human is reviewing
    blocked = client.post("/chat", json={"message": "hello?", "thread_id": thread_id})
    assert blocked.status_code == 409

    assert [a["thread_id"] for a in client.get("/approvals").json()] == [thread_id]

    decided = client.post(f"/approvals/{thread_id}", json={"approved": True, "note": "ok"}).json()
    assert decided["status"] == "completed"
    assert decided["reply"] == "Your refund was approved."
    assert client.get("/approvals").json() == []
    assert client.get("/refunds").json()[0]["status"] == "approved"


def test_deciding_twice_returns_404(client):
    thread_id = client.post("/chat", json={"message": "1042 damaged"}).json()["thread_id"]
    client.post(f"/approvals/{thread_id}", json={"approved": True})
    assert client.post(f"/approvals/{thread_id}", json={"approved": True}).status_code == 404


def test_empty_message_is_rejected(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_unknown_thread_returns_404(client):
    assert client.get("/threads/does-not-exist").status_code == 404