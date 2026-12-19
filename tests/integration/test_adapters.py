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

def test_streamed_tool_arguments(monkeypatch):
    from app.evaluation.metrics import score
    case = load("datasets/agents/example.json")[0]
    case.arguments = [{"topic": "policy"}]
    events = [
        dict(type="TOOL_CALL_START", toolCallId="x", toolCallName=case.tools[0]),
        dict(type="TOOL_CALL_ARGS", toolCallId="x", delta='{"topic":'),
        dict(type="TOOL_CALL_ARGS", toolCallId="x", delta='"policy"}'),
        dict(type="TOOL_CALL_RESULT", toolCallId="x", content='{"status":"ok"}'),
        dict(type="RUN_FINISHED"),
    ]
    body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response(text=body))
    result = agentpulse.run(case, {"url": "local"})
    assert score(case, result)["arguments"] == 1
    case.arguments = [{"topic": "wrong"}]
    assert score(case, result)["arguments"] == 0
