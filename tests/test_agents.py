import asyncio

import pytest
from mcp import Client

from app.llm import LLMError
from app.schemas import Quiz, ToolCall, Verdict
from mcp_server import create_server


def test_answer_route(services):
    result = services.agents.run("How do plants make food?")
    assert result.ok
    assert result.steps == ["planner", "researcher", "specialist", "checker"]


def test_quiz_route(services, llm):
    llm.tool = ToolCall(name="make_quiz", args={"topic": "plants", "count": 1})
    result = services.agents.run("Quiz me on plants")
    assert result.ok and result.quiz.questions[0].source_id == 0


def test_approved_plan_is_saved(services, llm):
    llm.tool = ToolCall(name="create_study_plan", args={"topic": "plants", "days": 1})
    assert services.agents.run("Plan my study").ok
    assert services.plans.list()[0].topic == "Plants"


def test_rejected_plan_is_retried_once_and_never_saved(services, llm):
    llm.tool = ToolCall(name="create_study_plan", args={"topic": "plants", "days": 1})
    llm.replies[Verdict] = Verdict(supported=False, reason="Not in passages")
    result = services.agents.run("Plan my study")
    assert not result.ok and result.plan is None
    assert result.steps.count("specialist") == 2
    assert services.plans.list() == []


def test_wrong_quiz_size_fails_without_asking_the_judge(services, llm):
    llm.tool = ToolCall(name="make_quiz", args={"topic": "plants", "count": 3})
    assert not services.agents.run("Quiz me").ok
    assert llm.calls.count(Quiz.__name__) == 2 and "Verdict" not in llm.calls


def test_bad_tool_arguments_are_rejected(services, llm):
    llm.tool = ToolCall(name="make_quiz", args={"topic": "plants", "count": 500})
    with pytest.raises(LLMError):
        services.agents.run("Quiz me")


def test_mcp_tools(services):
    async def use_server():
        async with Client(create_server(services)) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            found = await client.call_tool("search_material", {"query": "Coriolis winds"})
            bad = await client.call_tool("search_material", {"query": "x"})
            return names, found, bad

    names, found, bad = asyncio.run(use_server())
    assert names == {"search_material", "save_study_plan", "list_study_plans"}
    assert not found.is_error and "Coriolis" in str(found.content)
    assert bad.is_error
