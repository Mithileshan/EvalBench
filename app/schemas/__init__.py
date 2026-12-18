from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Case(BaseModel):
    id: str = Field(min_length=1)
    kind: Literal["rag", "agent", "llm"]
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    citations: list[str] = []
    tools: list[str] = []
    context: list[str] = []


class Result(BaseModel):
    answer: str
    citations: list[str] = []
    tools: list[str] = []
    context: list[str] = []
    tokens: int | None = None
    completed: bool = True


class Comparison(BaseModel):
    cases: list[Case] = Field(min_length=1, max_length=500)
    baseline: str = "baseline"
    candidate: str = "candidate"
    min_score: float = Field(.8, ge=0, le=1)
    max_drop: float = Field(0, ge=0, le=1)
    max_latency_ms: float | None = Field(None, gt=0)
    max_tokens: int | None = Field(None, gt=0)
    max_latency_increase_ms: float | None = Field(None, ge=0)
    max_token_increase: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case ID")
        return self
