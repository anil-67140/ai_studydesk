"""Checks the model wrappers with stand-in clients, without network calls."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.agents import TOOLS
from app.config import Settings
from app.llm import GeminiLLM, GroqLLM, LLMError
from app.reliability import FallbackLLM, Metrics, RateLimiter, TTLCache
from app.schemas import LLMAnswer

GOOD = '{"answered": true, "answer": "Yes", "cited_ids": [1]}'


def gemini(reply_text="", call=None) -> GeminiLLM:
    models = SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(
            text=reply_text, function_calls=[call] if call else None
        ),
        embed_content=lambda **kwargs: SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2]) for _ in kwargs["contents"]]
        ),
    )
    return GeminiLLM(Settings(_env_file=None), client=SimpleNamespace(models=models))


def groq(message: dict, status=200) -> GroqLLM:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"choices": [{"message": message}]})
    )
    return GroqLLM(Settings(_env_file=None), http=httpx.Client(transport=transport))


def test_gemini_structured_output_and_tool_call():
    assert gemini(GOOD).structured("s", "p", LLMAnswer).cited_ids == [1]
    call = SimpleNamespace(name="make_quiz", args={"topic": "cells"})
    assert gemini(call=call).choose_tool("s", "p", TOOLS).name == "make_quiz"
    assert len(gemini().embed_documents(["a", "b"])) == 2


@pytest.mark.parametrize("method", ["structured", "choose_tool"])
def test_unusable_reply_raises(method):
    last = LLMAnswer if method == "structured" else TOOLS
    with pytest.raises(LLMError):
        getattr(gemini("not json"), method)("s", "p", last)


def test_groq_structured_output_and_tool_call():
    assert groq({"content": GOOD}).structured("s", "p", LLMAnswer).answered
    function = {"name": "make_quiz", "arguments": json.dumps({"topic": "cells"})}
    call = groq({"tool_calls": [{"function": function}]}).choose_tool("s", "p", TOOLS)
    assert call.args == {"topic": "cells"}


def test_fallback_is_used_when_primary_fails():
    metrics = Metrics()
    llm = FallbackLLM(gemini("broken"), groq({"content": GOOD}), metrics)
    assert llm.structured("s", "p", LLMAnswer).answer == "Yes"
    assert metrics.snapshot() == {"fallbacks": 1}


def test_cache_expires_and_limiter_recovers():
    now = [0.0]
    cache = TTLCache(10, clock=lambda: now[0])
    limiter = RateLimiter(1, window=10, clock=lambda: now[0])
    cache.set("a", 1)
    assert cache.get("a") == 1 and limiter.allow("x") and not limiter.allow("x")
    now[0] = 11
    assert cache.get("a") is None and limiter.allow("x")


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM(Settings(_env_file=None))
