from app.schemas import Comparison
from app.services.datasets import load
from app.evaluation.runner import run


def test_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "test.db"))
    cases = load("datasets/rag/example.jsonl") + load("datasets/agents/example.json")
    assert run(Comparison(cases=cases, candidate="baseline"))["passed"]
    report = run(Comparison(cases=cases))
    assert not report["passed"]
    assert "citations" in report["rows"][0]["failures"]
    assert report["rows"][1]["failures"] == []
    cases[0].id = "missing"
    failed = run(Comparison(cases=cases))
    assert failed["rows"][0]["candidate"]["error"] == "KeyError"
    assert not failed["passed"]
