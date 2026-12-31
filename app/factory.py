"""Builds all services from the settings. Used by the API, MCP server and scripts."""
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from qdrant_client import QdrantClient

from app.agents import AgentService
from app.config import Settings
from app.meter import MeteredLLM
from app.store import Store
from app.llm import GeminiLLM, GroqLLM
from app.rag import RAGService
from app.reliability import FallbackLLM, Metrics
from app.retrieval import HybridRetriever, open_qdrant
from app.tools import PlanStore
from app.tracing import Tracer


@dataclass
class Services:
    rag: RAGService
    agents: AgentService
    plans: PlanStore
    metrics: Metrics = field(default_factory=Metrics)
    client: QdrantClient | None = None

    def close(self) -> None:
        self.rag.tracer.flush()
        if self.client is not None:
            self.client.close()


def build_services(settings: Settings) -> Services:
    metrics = Metrics()
    backup = GroqLLM(settings) if settings.groq_api_key.get_secret_value() else None
    llm = FallbackLLM(GeminiLLM(settings), backup, metrics)
    llm = MeteredLLM(llm, metrics, prices=(settings.price_input_per_million, settings.price_output_per_million))
    client = open_qdrant(settings)
    retriever = HybridRetriever(client, settings.collection)
    retriever.load()
    rag = RAGService(retriever, llm, settings.rerank, Tracer.from_settings(settings))
    folder = Path(settings.storage_path)
    folder.mkdir(parents=True, exist_ok=True)
    plans = Store(settings.database_url) if settings.database_url else PlanStore(folder / "plans.json")
    saver = SqliteSaver(sqlite3.connect(folder / "checkpoints.db", check_same_thread=False))
    return Services(rag, AgentService(rag, plans, saver, settings.approve_plans), plans, metrics, client)
