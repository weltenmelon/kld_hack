from typing import Literal
from pydantic import BaseModel, Field, field_validator

SKILLS = ["product", "needs", "objections", "closing"]
RUBRIC = ["needs", "product", "objections", "closing", "tone", "compliance"]
Skill = Literal["product", "needs", "objections", "closing"]


class Profile(BaseModel):
    summary: str
    strengths: list[str] = []
    gaps: list[str] = []
    advice: str = ""


class OpenAnswerScore(BaseModel):
    skill: Skill
    score: int = Field(ge=1, le=5)
    comment: str


class Mistake(BaseModel):
    quote: str
    why: str
    better: str


class Evaluation(BaseModel):
    scores: dict[str, int]
    strengths: list[str] = []
    mistakes: list[Mistake] = []
    fact_errors: list[str] = []
    next_steps: list[str] = []
    read_next: list[str] = []          # source_id из KB

    @field_validator("scores")
    @classmethod
    def clamp(cls, v):
        return {k: max(1, min(5, int(v.get(k, 3)))) for k in RUBRIC}
