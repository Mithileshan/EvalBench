from fastapi.testclient import TestClient
from app.main import app
from app.services.datasets import load


def test_history_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "test.db"))
    client = TestClient(app)
    cases = [c.model_dump() for c in load("datasets/llm/example.json")]
    report = client.post("/runs", json={"cases": cases}).json()
    assert report["passed"]
    assert client.get("/runs").json() == [report["id"]]
    url = "/runs/" + report["id"]
    assert client.get(url).json() == report
    assert "capital,candidate" in client.get(url + "?csv=true").text
    assert client.post("/runs", json={"cases": cases, "baseline": "unknown"}).status_code == 422
    assert client.get("/runs/nope").status_code == 404
