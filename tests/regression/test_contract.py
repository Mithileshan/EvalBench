import pytest

from app.evaluation import runner
from app.schemas import Case, Comparison


@pytest.fixture
def evaluate(monkeypatch, tmp_path):
    monkeypatch.setenv("EVALBENCH_DB", str(tmp_path / "checks.db"))
    monkeypatch.delenv("EVALBENCH_JUDGE", raising=False)

    def execute(expected, actual, **options):
        cases = [Case(id="x", kind="rag", reference="here", question="where",
                      context=["here"], **expected),
                 Case(id="control", kind="llm", reference="ok", question="ok?")]
        base = dict(answer="here", **expected)
        configs = {key: dict(adapter="mock", responses={"x": response, "control": {"answer": "ok"}})
                   for key, response in [("baseline", base), ("candidate", {**base, **actual})]}
        monkeypatch.setattr(runner, "configs", lambda: configs)
        return runner.run(Comparison(cases=cases, **options))
    return execute


def test_original_counterexample(evaluate):
    result = evaluate({}, {"citations": ["invalid"]})
    assert result["aggregate"] == {"baseline": 1, "candidate": .9}
    assert result["rows"][0]["candidate"]["score"] == .8
    assert result["rows"][1]["passed"] and not result["passed"]
    assert "critical: citations" in result["rows"][0]["failures"]


@pytest.mark.parametrize("expected,actual,metric", [
    ({}, {"answer": "wrong"}, "correctness"),
    ({"citations": ["source"]}, {"citations": []}, "citations"),
    ({"citations": ["source"]}, {"citations": ["invented"]}, "citations"),
    ({"tools": ["find"]}, {"tools": ["delete"]}, "tools"),
    ({"tools": ["find"]}, {"tools": []}, "tools"),
    ({}, {"tools": ["find"]}, "tools"),
    ({"tools": ["find"], "arguments": [{"n": 2}]}, {"arguments": [{"n": 1}]}, "arguments"),
])
def test_critical_even_with_relaxed_means(evaluate, expected, actual, metric):
    report = evaluate(expected, actual, max_drop=1, min_score=0)
    assert not report["passed"]
    assert "critical: " + metric in report["rows"][0]["failures"]


def test_thresholds(evaluate):
    assert evaluate({"citations": ["a"]}, {})["passed"]
    args = dict(critical=[], max_drop=1, min_score=.8, max_average_drop=.1)
    assert evaluate({}, {"citations": ["x"]}, **args)["passed"]
    assert not evaluate({}, {"citations": ["x"]}, min_average=.91, **args)["passed"]
    assert not evaluate({}, {}, minimums={"faithfulness": .5})["passed"]
    assert not evaluate({}, {"answer": None})["passed"]
    with pytest.raises(ValueError):
        Comparison(cases=[])
