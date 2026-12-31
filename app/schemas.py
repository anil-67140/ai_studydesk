"""Pydantic models: every input and output is validated here."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Document(BaseModel):
    id: int = Field(ge=0)
    text: str = Field(min_length=1)


class SearchHit(Document):
    score: float


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class AgentRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    message: str = Field(min_length=3, max_length=500)


class LLMAnswer(BaseModel):
    answered: bool
    answer: str
    cited_ids: list[int]


class AskResponse(BaseModel):
    answered: bool
    answer: str
    sources: list[SearchHit]


class Ranking(BaseModel):
    ids: list[int]


class Verdict(BaseModel):
    supported: bool
    reason: str


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    source_id: int


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=1, max_length=5)


class PlanDay(BaseModel):
    day: int = Field(ge=1, le=14)
    goal: str = Field(min_length=1, max_length=200)
    tasks: list[str] = Field(min_length=1, max_length=5)


class StudyPlan(BaseModel):
    topic: str = Field(min_length=1, max_length=100)
    days: list[PlanDay] = Field(min_length=1, max_length=14)


# Arguments of the tools the planner agent can call
class AnswerArgs(BaseModel):
    topic: str = Field(min_length=1, max_length=500, description="What to search for")


class QuizArgs(AnswerArgs):
    count: int = Field(default=3, ge=1, le=5, description="Number of questions")


class PlanArgs(AnswerArgs):
    days: int = Field(default=3, ge=1, le=14, description="Length of the plan")


class ToolCall(BaseModel):
    name: Literal["answer_question", "make_quiz", "create_study_plan"]
    args: dict


class AgentResponse(BaseModel):
    thread_id: str | None = None
    tool: str
    ok: bool
    message: str
    quiz: Quiz | None = None
    plan: StudyPlan | None = None
    sources: list[SearchHit] = []
    steps: list[str] = []

    @model_validator(mode="after")
    def failed_runs_carry_no_content(self):
        if not self.ok:
            self.quiz, self.plan, self.sources = None, None, []
        return self


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_]{3,30}$")
    password: str = Field(min_length=8, max_length=100)
