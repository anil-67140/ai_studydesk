import os
import uuid
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from app.agents import AgentService
from app.schemas import ToolCall
from app.store import Store

def test_plan_needs_approval_and_is_private(rag, llm, tmp_path):
    llm.tool = ToolCall(name="create_study_plan", args={"topic": "plants", "days": 1})
    store = Store(f"sqlite:///{tmp_path}/t.db")
    agents = AgentService(rag, store, InMemorySaver(), True)
    result = agents.run("plan plants", "ali")
    assert result.thread_id and not store.list("ali")
    assert agents.resume(result.thread_id, True, "sara") is None
    assert agents.resume(result.thread_id, True, "ali").ok
    assert len(store.list("ali")) == 1 and not store.list("sara")

def test_passwords(tmp_path):
    store = Store(f"sqlite:///{tmp_path}/u.db")
    assert store.register("ali", "password1") and not store.register("ali", "other")
    assert store.verify("ali", "password1") and not store.verify("ali", "wrong")

def test_accounts_replace_api_key(services, tmp_path):
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import create_app
    settings = Settings(_env_file=None, app_api_key="shared", jwt_secret="s" * 40,
                        database_url=f"sqlite:///{tmp_path}/a.db")
    services.plans = Store(settings.database_url)
    with TestClient(create_app(services, settings)) as api:
        assert api.get("/plans").status_code == 401
        token = api.post("/auth/register", json={"username": "ali", "password": "password1"}).json()["access_token"]
        assert api.get("/plans", headers={"Authorization": f"Bearer {token}"}).status_code == 200

def test_resume_after_failure_and_memory(rag, llm, tmp_path):
    from app.llm import LLMError
    store = Store(os.getenv("TEST_DATABASE_URL", f"sqlite:///{tmp_path}/r.db"))
    agents = AgentService(rag, store, InMemorySaver())
    user = uuid.uuid4().hex
    original, llm.structured = llm.structured, lambda *a: (_ for _ in ()).throw(LLMError("down"))
    with pytest.raises(LLMError) as failed:
        agents.run("what do plants use", user)
    llm.structured = original
    assert agents.retry(failed.value.thread_id, "someone-else") is None
    assert agents.retry(failed.value.thread_id, user).ok
    assert any(m.startswith("Assistant:") for m in store.history(user))
