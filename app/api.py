"""
ShopAssist REST API (FastAPI).

Two kinds of users:
- Customers chat with the agent:          POST /chat
- Support agents review refund requests:  GET /approvals, POST /approvals/{thread_id}

Each conversation has a thread_id. The agent's checkpointer remembers each
thread, including threads that are paused waiting for human approval.

Run:
    uvicorn app.api:app --reload --port 8000
Interactive docs (try every endpoint in the browser):
    http://127.0.0.1:8000/docs
"""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import store
from app.agent import build_graph, resume_with_decision, send_message
from app.rag import get_embeddings

# Shared state for this server process
agent_app = None
pending_approvals: dict[str, dict] = {}  # thread_id -> approval request waiting for a human


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Build the agent once when the server starts (loading it per request would be slow)."""
    global agent_app
    get_embeddings()  # load the embedding model now, not during the first customer question
    agent_app = build_graph()
    yield


app = FastAPI(
    title="ShopAssist API",
    description="AI customer support agent for ShopNest, with human-approved refunds.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response models (FastAPI validates these automatically)
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["Where is my order 1044?"])
    thread_id: str | None = Field(None, description="Leave empty to start a new conversation")


class ChatResponse(BaseModel):
    thread_id: str
    status: str  # "completed" or "pending_approval"
    reply: str | None = None
    approval_request: dict | None = None


class DecisionRequest(BaseModel):
    approved: bool
    note: str = Field("", max_length=500)
    reviewer: str = Field("support_agent", max_length=100)


def _to_response(thread_id: str, result: dict) -> ChatResponse:
    if result["approval_request"]:
        pending_approvals[thread_id] = result["approval_request"]
        return ChatResponse(thread_id=thread_id, status="pending_approval",
                            approval_request=result["approval_request"])
    pending_approvals.pop(thread_id, None)
    return ChatResponse(thread_id=thread_id, status="completed", reply=result["reply"])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Simple check that the server is running."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a customer message to the agent."""
    thread_id = request.thread_id or str(uuid.uuid4())
    if thread_id in pending_approvals:
        raise HTTPException(
            status_code=409,
            detail="This conversation is waiting for a support agent to review a refund.",
        )
    result = send_message(agent_app, thread_id, request.message, verbose=False)
    return _to_response(thread_id, result)


@app.get("/approvals")
def list_pending_approvals():
    """Refund requests waiting for a human decision (support agent view)."""
    return [{"thread_id": tid, **req} for tid, req in pending_approvals.items()]


@app.post("/approvals/{thread_id}", response_model=ChatResponse)
def decide(thread_id: str, decision: DecisionRequest):
    """Approve or reject a pending refund. The agent then replies to the customer."""
    if thread_id not in pending_approvals:
        raise HTTPException(status_code=404, detail="No pending approval for this conversation.")
    result = resume_with_decision(
        agent_app, thread_id, approved=decision.approved,
        note=decision.note, reviewer=decision.reviewer, verbose=False,
    )
    return _to_response(thread_id, result)


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str):
    """Conversation history (customer and assistant messages only)."""
    state = agent_app.get_state({"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", []) if state.values else []
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    history = [
        {"role": "customer" if m.type == "human" else "assistant", "content": m.content}
        for m in messages
        if m.type == "human" or (m.type == "ai" and m.content)
    ]
    return {
        "thread_id": thread_id,
        "status": "pending_approval" if thread_id in pending_approvals else "completed",
        "messages": history,
    }


@app.get("/refunds")
def list_refunds():
    """Audit trail of all refund decisions."""
    return store.list_refund_requests()