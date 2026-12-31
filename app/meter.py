"""Per-call latency, failures, estimated tokens and a call budget."""
import logging, time
from contextvars import ContextVar

agent: ContextVar[str] = ContextVar("agent", default="other")
usage: ContextVar[tuple | None] = ContextVar("usage", default=None)  # real counts from the provider
logger = logging.getLogger("studydesk")
budget: ContextVar[list | None] = ContextVar("budget", default=None)

class MeteredLLM:
    def __init__(self, llm, metrics, max_calls: int = 8, prices=(0.0, 0.0)):
        self.prices = prices  # USD per million input and output tokens
        self.llm, self.metrics, self.max_calls = llm, metrics, max_calls

    def __getattr__(self, name):  # embeddings pass straight through
        return getattr(self.llm, name)

    def _call(self, method, system, prompt, extra):
        from app.llm import LLMError
        used = budget.get()
        if used is not None:
            used[0] += 1
            if used[0] > self.max_calls:
                raise LLMError("Model call budget exceeded")
        usage.set(None)
        start = time.perf_counter()
        try:
            result = getattr(self.llm, method)(system, prompt, extra)
        except LLMError:
            self.metrics.add("llm_failures")
            raise
        estimate = ((len(system) + len(prompt)) // 4, len(result.model_dump_json()) // 4)
        real = usage.get()
        tokens_in, tokens_out = real or estimate
        cost = (tokens_in * self.prices[0] + tokens_out * self.prices[1]) / 1_000_000
        self.metrics.add("llm_calls"); self.metrics.add("cost_usd", cost)
        self.metrics.add("tokens" if real else "estimated_tokens", tokens_in + tokens_out)
        self.metrics.add(f"tokens_{agent.get()}", tokens_in + tokens_out)
        ms = (time.perf_counter() - start) * 1000
        self.metrics.add(f"ms_{agent.get()}", ms)
        logger.info("llm agent=%s ms=%.0f tokens=%s cost=%.6f", agent.get(), ms, tokens_in + tokens_out, cost)
        return result

    def structured(self, system, prompt, schema):
        return self._call("structured", system, prompt, schema)

    def choose_tool(self, system, prompt, tools):
        return self._call("choose_tool", system, prompt, tools)
