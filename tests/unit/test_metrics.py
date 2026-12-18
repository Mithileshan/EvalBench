import pytest
from app.evaluation.metrics import score
from app.schemas import Case, Comparison, Result


def test_tools_and_context():
    case = Case(id="1", kind="agent", question="Which?", reference="red", tools=["find", "read"])
    metrics = score(case, Result(answer="red", context=["blue"], tools=["read", "find"]))
    assert metrics["grounding"] == metrics["tools"] == 0
    assert metrics["correctness"] == 1
    with pytest.raises(ValueError):
        Comparison(cases=[case, case])
