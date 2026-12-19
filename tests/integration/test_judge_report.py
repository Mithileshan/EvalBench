import json

from app.evaluation import runner
from app.evaluation.metrics import score
from app.schemas import Case, Comparison, Result


def test_deterministic_metrics_do_not_include_judge_names():
    case = Case(id="leave", kind="rag", question="How much leave?", reference="22 days",
                citations=["policy.txt"], context=["Staff receive 22 days of leave."])
    result = Result(answer="22 days", citations=["policy.txt"])
    metrics = score(case, result)
    assert "faithfulness" not in metrics and "answer_relevancy" not in metrics
    assert metrics["correctness"] == metrics["citations"] == 1.0


def test_judge_metrics_are_advisory_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "judge.db"))
    monkeypatch.setenv("EVALBENCH_JUDGE", "1")
    monkeypatch.delenv("EVALBENCH_JUDGE_GATE", raising=False)
    monkeypatch.setattr(runner, "configs", lambda: {
        "baseline": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
        "candidate": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
    })
    monkeypatch.setattr(runner, "judge_scores", lambda case, result: {
        "answer_relevancy": 1.0, "faithfulness": 0.0,
    })
    case = Case(id="x", kind="llm", question="ok?", reference="ok")
    report = runner.run(Comparison(cases=[case]))
    assert report["passed"]  # the judge does not silently decide the gate
    assert report["judge"] == {
        "enabled": True, "authoritative": False, "advisory": True,
        "policy": "advisory only; deterministic metrics decide the gate",
    }
    side = report["rows"][0]["candidate"]
    assert side["judge_status"] == "evaluated"
    assert side["judge_score"] == 0.5
    assert "judge_status" in runner.export_csv(report)


def test_judge_gate_option_includes_judge_metrics(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "judge2.db"))
    monkeypatch.setenv("EVALBENCH_JUDGE", "1")
    monkeypatch.setenv("EVALBENCH_JUDGE_GATE", "1")
    monkeypatch.setattr(runner, "configs", lambda: {
        "baseline": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
        "candidate": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
    })
    scores = iter([{"answer_relevancy": 1.0, "faithfulness": 1.0},
                   {"answer_relevancy": 1.0, "faithfulness": 0.0}])
    monkeypatch.setattr(runner, "judge_scores", lambda case, result: next(scores))
    case = Case(id="x", kind="llm", question="ok?", reference="ok")
    report = runner.run(Comparison(cases=[case]))
    assert not report["passed"]
    assert report["judge"]["authoritative"]
    assert "faithfulness" in report["rows"][0]["failures"]


def test_judge_failure_is_not_a_successful_evaluation(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "judge3.db"))
    monkeypatch.setenv("EVALBENCH_JUDGE", "1")
    monkeypatch.delenv("EVALBENCH_JUDGE_GATE", raising=False)
    monkeypatch.setattr(runner, "configs", lambda: {
        "baseline": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
        "candidate": {"adapter": "mock", "responses": {"x": {"answer": "ok"}}},
    })

    def broken(case, result):
        raise ValueError("judge could not parse the response")

    monkeypatch.setattr(runner, "judge_scores", broken)
    case = Case(id="x", kind="rag", question="ok?", reference="ok", context=["ok"])
    report = runner.run(Comparison(cases=[case]))
    assert not report["passed"]
    side = report["rows"][0]["candidate"]
    assert side["error"] == "ValueError"
    assert side["judge_status"] == "failed"
    assert side["judge_score"] is None
    assert "adapter or metric failure" in report["rows"][0]["failures"]
    assert report["decision"] != "All cases and aggregate thresholds passed"
    assert (tmp_path / "judge3.db").exists()
