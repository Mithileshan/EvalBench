from app.evaluation.regression import compare
from app.schemas import Comparison
from app.services.datasets import load


def test_budgets():
    rules = Comparison(cases=load("datasets/llm/example.json"), max_token_increase=1,
                       max_latency_increase_ms=5)
    base = dict(metrics={}, score=1, latency_ms=1, tokens=10)
    assert not compare(base, base, rules)
    assert compare(base, dict(base, latency_ms=7, tokens=12), rules) == [
        "latency increase", "token increase"]
