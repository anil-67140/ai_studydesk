"""Shared fixtures. Tests need no API key and no internet."""
import pytest
from qdrant_client import QdrantClient

from app.agents import AgentService
from app.config import Settings
from app.factory import Services
from app.rag import RAGService
from app.retrieval import HybridRetriever
from app.schemas import (
    Document, LLMAnswer, PlanDay, Quiz, QuizQuestion, Ranking, StudyPlan, ToolCall, Verdict,
)
from app.tools import PlanStore

DOCS = [
    Document(id=0, text="Photosynthesis lets plants make glucose using sunlight."),
    Document(id=1, text="Mitochondria release energy from glucose in cells."),
    Document(id=2, text="The Coriolis effect bends global winds."),
]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


class FakeLLM:
    def __init__(self):
        self.replies = {
            LLMAnswer: LLMAnswer(answered=True, answer="Plants use sunlight.", cited_ids=[0]),
            Ranking: Ranking(ids=[2, 1, 0]),
            Verdict: Verdict(supported=True, reason=""),
            Quiz: Quiz(questions=[QuizQuestion(
                question="What do plants use?", options=["Sunlight", "Sand", "Salt", "Steel"],
                correct_index=0, source_id=0)]),
            StudyPlan: StudyPlan(topic="Plants", days=[PlanDay(day=1, goal="Learn", tasks=["Read"])]),
        }
        self.tool = ToolCall(name="answer_question", args={"topic": "plants"})
        self.query_vector = [1.0, 0.0, 0.0]
        self.prompts: list[str] = []
        self.calls: list[str] = []
        self.error: Exception | None = None

    def embed_documents(self, texts):
        return VECTORS[: len(texts)]

    def embed_query(self, text):
        return self.query_vector

    def structured(self, system, prompt, schema):
        if self.error:
            raise self.error
        self.prompts.append(prompt)
        self.calls.append(schema.__name__)
        return self.replies[schema]

    def choose_tool(self, system, prompt, tools):
        if self.error:
            raise self.error
        return self.tool


@pytest.fixture
def retriever():
    client = QdrantClient(":memory:")
    result = HybridRetriever(client, "test")
    result.index(DOCS, VECTORS)
    yield result
    client.close()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def rag(retriever, llm):
    return RAGService(retriever, llm)


@pytest.fixture
def services(rag, tmp_path):
    plans = PlanStore(tmp_path / "plans.json")
    return Services(rag, AgentService(rag, plans), plans)


@pytest.fixture
def settings():
    return Settings(_env_file=None, app_api_key="", require_auth=False)
