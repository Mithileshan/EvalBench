from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Case(BaseModel):
    id: str = Field(min_length=1)
    kind: Literal["rag", "agent", "llm"]
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    citations: list[str] = []
    tools: list[str] = []
    arguments: list[dict] | None = None
    context: list[str] = []


    @model_validator(mode="after")
    def align(self):
        if self.arguments is not None and len(self.arguments) != len(self.tools):
            raise ValueError("Supply one argument object per expected call")
        return self


class Result(BaseModel):
    answer: str
    citations: list[str] = []
    tools: list[str] = []
    arguments: list[dict] | None = None
    context: list[str] = []
    tokens: int | None = None
    completed: bool = True


class Comparison(BaseModel):
    cases: list[Case] = Field(min_length=1, max_length=500)
    baseline: str = "baseline"
    candidate: str = "candidate"
    min_score: float = Field(.8, ge=0, le=1)
    max_drop: float = Field(0, ge=0, le=1)
    critical: set[Literal["correctness", "completion", "citations", "tools", "arguments"]] = {
        "correctness", "completion", "citations", "tools", "arguments"}
    minimums: dict[str, float] = {}
    min_average: float = Field(0, ge=0, le=1)
    max_average_drop: float = Field(1, ge=0, le=1)
    max_latency_ms: float | None = Field(None, gt=0)
    max_tokens: int | None = Field(None, gt=0)
    max_latency_increase_ms: float | None = Field(None, ge=0)
    max_token_increase: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case ID")
        if any(not 0 <= v <= 1 for v in self.minimums.values()):
            raise ValueError("Metric limits must be in [0,1]")
        return self
