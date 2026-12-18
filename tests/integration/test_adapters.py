import json

import httpx

from app.adapters import agentpulse, documind, ollama
from app.services.datasets import load


def response(**kwargs):
    return httpx.Response(200, request=httpx.Request("POST", "http://localhost"), **kwargs)


def test_documind_and_chat(monkeypatch):
    case = load("datasets/rag/example.jsonl")[0]
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response(json={
        "status": "answered", "answer": "22 days",
        "citations": [{"filename": "policy.txt", "excerpt": "22 days"}]}))
    result = documind.run(case, {"url": "local"})
    assert result.context == ["22 days"] and result.citations == case.citations
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response(json={
        "choices": [{"message": {"content": "22 days"}}], "usage": {"total_tokens": 10}}))
    assert ollama.run(case, {"url": "local", "model": "test"}).tokens == 10


def test_failed_tool(monkeypatch):
    case = load("datasets/agents/example.json")[0]
    events = [dict(type="TOOL_CALL_START", toolCallId="x", toolCallName="search_repositories"),
              dict(type="TOOL_CALL_RESULT", toolCallId="x", content='{"error":"timeout"}'),
              dict(type="RUN_FINISHED")]
    text = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response(text=text))
    result = agentpulse.run(case, {"url": "local"})
    assert not result.completed and not result.tools
