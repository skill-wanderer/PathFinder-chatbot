from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import app.routers.chat as chat_module
from app.main import app
from app.models.schemas import ChatMessage, Source
from app.routers.chat import PERSONALITY_PROMPTS, _build_messages

SOURCE = Source(title="Page", url="https://a.com/p", chunk_index=0, total_chunks=1, score=0.9)


@pytest.fixture
def client(monkeypatch, settings) -> TestClient:
    """TestClient without lifespan, with every external dependency stubbed out."""
    monkeypatch.setattr(chat_module, "get_settings", lambda: settings)
    monkeypatch.setattr(chat_module, "get_embeddings", lambda: MagicMock())
    monkeypatch.setattr(chat_module, "get_qdrant", lambda: MagicMock())
    monkeypatch.setattr(chat_module, "get_pg_pool", lambda: None)
    return TestClient(app)


@pytest.fixture
def retrieve(monkeypatch) -> MagicMock:
    fake = MagicMock(return_value=("some context", [SOURCE]))
    monkeypatch.setattr(chat_module, "retrieve_chunks", fake)
    return fake


@pytest.fixture
def llm(monkeypatch) -> MagicMock:
    fake = MagicMock()
    fake.ainvoke = AsyncMock(return_value=AIMessage(content="the answer"))
    monkeypatch.setattr(chat_module, "get_llm", lambda: fake)
    return fake


# --- domain / domains merge ---------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, None),
        ({"domain": "a.com"}, ["a.com"]),
        ({"domains": ["a.com", "b.com"]}, ["a.com", "b.com"]),
        ({"domain": "c.com", "domains": ["a.com"]}, ["a.com", "c.com"]),
        # domain already present in domains must not be duplicated
        ({"domain": "a.com", "domains": ["a.com", "b.com"]}, ["a.com", "b.com"]),
        # empty domains list behaves like no domains
        ({"domain": "a.com", "domains": []}, ["a.com"]),
        ({"domains": []}, None),
    ],
)
def test_domain_and_domains_are_merged(client, retrieve, llm, payload, expected):
    resp = client.post("/api/chat", json={"question": "hi", **payload})
    assert resp.status_code == 200
    assert retrieve.call_args.kwargs["domains"] == expected


def test_url_filter_is_forwarded(client, retrieve, llm):
    client.post("/api/chat", json={"question": "hi", "url": "https://a.com/x"})
    assert retrieve.call_args.kwargs["url"] == "https://a.com/x"


# --- response content handling ------------------------------------------------


def test_string_answer_is_returned_with_sources(client, retrieve, llm):
    resp = client.post("/api/chat", json={"question": "hi"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "the answer"
    assert body["sources"] == [SOURCE.model_dump()]


def test_list_content_is_flattened_to_text(client, retrieve, llm):
    llm.ainvoke.return_value = AIMessage(
        content=[
            {"type": "text", "text": "Hello, "},
            "world",
            {"type": "image_url", "image_url": "ignored"},
            {"type": "text", "text": "!"},
        ]
    )
    resp = client.post("/api/chat", json={"question": "hi"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Hello, world!"


def test_no_sources_short_circuits_without_calling_llm(client, retrieve, llm):
    retrieve.return_value = ("", [])
    resp = client.post("/api/chat", json={"question": "hi"})
    assert resp.status_code == 200
    assert resp.json() == {
        "answer": "I couldn't find any relevant information from the website for your question.",
        "sources": [],
    }
    llm.ainvoke.assert_not_called()


def test_llm_failure_maps_to_502(client, retrieve, llm):
    llm.ainvoke.side_effect = RuntimeError("boom")
    resp = client.post("/api/chat", json={"question": "hi"})
    assert resp.status_code == 502
    assert "boom" in resp.json()["detail"]


# --- prompt construction --------------------------------------------------------


def test_system_prompt_contains_context_and_personality(client, retrieve, llm):
    client.post("/api/chat", json={"question": "hi", "personality": "admiral"})
    messages = llm.ainvoke.call_args.args[0]
    system = messages[0]
    assert isinstance(system, SystemMessage)
    assert "some context" in system.content
    assert system.content.endswith(PERSONALITY_PROMPTS[chat_module.Personality.admiral])


def test_no_personality_by_default(client, retrieve, llm):
    client.post("/api/chat", json={"question": "hi"})
    system = llm.ainvoke.call_args.args[0][0].content
    for prompt in PERSONALITY_PROMPTS.values():
        assert prompt not in system


def test_history_is_converted_to_langchain_messages():
    history = [
        ChatMessage(role="user", content="first"),
        ChatMessage(role="assistant", content="reply"),
    ]
    messages = _build_messages("sys", history, "now")
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert [m.content for m in messages] == ["sys", "first", "reply", "now"]


# --- validation -----------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "hi", "personality": "pirate"},
        {"question": "hi", "history": [{"role": "system", "content": "x"}]},
    ],
)
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


# --- /api/domains ---------------------------------------------------------------


def test_domains_endpoint(client, monkeypatch):
    monkeypatch.setattr(chat_module, "list_domains", lambda qdrant, settings: ["a.com", "b.com"])
    resp = client.get("/api/domains")
    assert resp.status_code == 200
    assert resp.json() == {"domains": ["a.com", "b.com"]}


def test_domains_endpoint_maps_qdrant_failure_to_502(client, monkeypatch):
    def explode(qdrant, settings):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(chat_module, "list_domains", explode)
    resp = client.get("/api/domains")
    assert resp.status_code == 502
    assert "qdrant down" in resp.json()["detail"]
