import pytest
from pydantic import BaseModel


def test_judge_keeps_each_metric_schema_separate():
    pytest.importorskip("deepeval")
    from app.evaluation.local_judge import StructuredJudge

    class Claims(BaseModel):
        claims: list[str]

    class Verdict(BaseModel):
        verdict: str

    judge = StructuredJudge(model="test", base_url="http://127.0.0.1:8080/v1", api_key="local")
    claims = judge._request(Claims)
    verdict = judge._request(Verdict)
    assert "response_format" not in judge.generation_kwargs
    for request, schema in [(claims, Claims), (verdict, Verdict)]:
        fmt = request.generation_kwargs["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["schema"] == schema.model_json_schema()
