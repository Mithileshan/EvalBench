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

def test_native_judge_schema(monkeypatch):
    pytest.importorskip("deepeval")
    import httpx
    from app.evaluation.local_judge import StructuredJudge

    class Verdict(BaseModel):
        verdict: str

    def post(url, json, timeout):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert json["think"] is False and json["format"] == Verdict.model_json_schema()
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"message": {"content": '{"verdict":"yes"}'}})

    monkeypatch.setattr(httpx, "post", post)
    judge = StructuredJudge(model="test", base_url="http://127.0.0.1:11434/api", api_key="local")
    assert judge.generate("check", Verdict)[0].verdict == "yes"
    judge.base_url = "https://example.invalid/api"
    with pytest.raises(ValueError):
        judge.generate("check", Verdict)


def test_deepeval_tool_correctness_checks_names_order_and_arguments():
    pytest.importorskip("deepeval")
    from deepeval.models import DeepEvalBaseLLM

    from app.evaluation.metrics import deep_eval_tools
    from app.schemas import Case, Result

    class UnusedModel(DeepEvalBaseLLM):
        def __init__(self):
            pass

        def load_model(self):
            return self

        def generate(self, *args, **kwargs):
            raise AssertionError("deterministic tool scoring must not call the model")

        async def a_generate(self, *args, **kwargs):
            raise AssertionError("deterministic tool scoring must not call the model")

        def get_model_name(self):
            return "unused"

    case = Case(
        id="agent",
        kind="agent",
        question="Find repositories",
        reference="done",
        tools=["search", "details"],
        arguments=[{"query": "web"}, {"owner": "a", "repo": "b"}],
    )
    correct = Result(
        answer="done",
        tools=["search", "details"],
        arguments=[{"query": "web"}, {"owner": "a", "repo": "b"}],
    )
    assert deep_eval_tools(case, correct, UnusedModel()) == 1.0
    wrong_argument = correct.model_copy(
        update={"arguments": [{"query": "other"}, {"owner": "a", "repo": "b"}]}
    )
    assert deep_eval_tools(case, wrong_argument, UnusedModel()) == 0.0
    out_of_order = correct.model_copy(
        update={
            "tools": ["details", "search"],
            "arguments": [{"owner": "a", "repo": "b"}, {"query": "web"}],
        }
    )
    assert deep_eval_tools(case, out_of_order, UnusedModel()) == 0.0
