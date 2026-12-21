"""
Shared test setup.

Unit tests must be fast, free and repeatable, so they never call the real
LLM or download the embedding model:
- every test gets its own throwaway SQLite database
- RAG uses a fake embedding model and a throwaway vector store
- the agent uses a scripted fake LLM (we decide exactly what it "says")
"""

import importlib.util
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app import rag, store

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_create_db():
    spec = importlib.util.spec_from_file_location(
        "create_db", PROJECT_ROOT / "scripts" / "create_db.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def test_db(tmp_path, monkeypatch, capsys):
    """A fresh copy of the store database for every test."""
    db_path = tmp_path / "shop.db"
    _load_create_db().main(db_path)
    capsys.readouterr()  # hide the script's printed summary
    monkeypatch.setattr(store, "DB_PATH", db_path)
    return db_path


@pytest.fixture(autouse=True)
def fake_rag(tmp_path, monkeypatch):
    """Use a fake embedding model and a temporary vector store (no download)."""
    monkeypatch.setattr(rag, "_embeddings", DeterministicFakeEmbedding(size=64))
    monkeypatch.setattr(rag, "CHROMA_DIR", tmp_path / "chroma")
    rag.build_index()


class ScriptedLLM(FakeMessagesListChatModel):
    """Fake LLM that returns pre-written messages in order and accepts bind_tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name, args, call_id="call-1"):
    """An AI message in which the 'LLM' asks to call a tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def scripted_llm():
    """Factory: scripted_llm([msg1, msg2, ...]) -> fake LLM."""
    return lambda responses: ScriptedLLM(responses=responses)