from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["balanced", "maximum", "saver"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RequestData(Strict):
    prompt: str = Field(min_length=1, max_length=12000)
    policy: Mode = "balanced"
    cap: float | None = Field(
        None, ge=0, le=100, strict=True, description="Historical USD per 1,000"
    )
    session_id: UUID | None = None

    @model_validator(mode="after")
    def valid(self):
        if not self.prompt.strip() or "\x00" in self.prompt:
            raise ValueError("Enter a valid prompt")
        if (self.session_id is not None) != (self.policy == "saver"):
            raise ValueError("Only Budget Saver requires a session")
        if self.policy != "balanced" and self.cap is not None:
            raise ValueError("Only Balanced accepts a request cap")
        return self


class NewSession(Strict):
    horizon: int = Field(100, ge=1, le=1000, strict=True)
    total_usd: float = Field(0.015, gt=0, le=100, strict=True)
    cap: float = Field(0.5, gt=0, le=100, strict=True)


class SessionView(NewSession):
    id: str
    count: int
    estimated: float
    observed: float | None
    remaining: float
    settled: int
    dual: float
    multiplier: float


class Feedback(Strict):
    decision_id: UUID
    cost_usd: float = Field(ge=0, le=100, strict=True)


class Candidate(BaseModel):
    model: str
    quality: float
    expected: float
    q90: float
    bound: float
    score: float
    feasible: bool | None


class Result(BaseModel):
    id: str | None = None
    timestamp: str
    policy: Mode
    version: str
    selected: Candidate | None
    candidates: list[Candidate]
    abstained: bool
    reason: str | None
    factors: list[str]
    warnings: list[str]
    latency_ms: float
    cap: float | None
    session_id: str | None
    observed_usd: float | None = None
    session: SessionView | None = None


class ModelInfo(BaseModel):
    model: str
    quality: float
    cost: float
    availability: str


class Analytics(BaseModel):
    count: int
    estimated: float
    observed: float | None
    latency: float
    abstention: float
    models: dict[str, int]
    policies: dict[str, int]
