"""Per-call latency, failures, estimated tokens and a call budget."""
import logging, time
from contextvars import ContextVar

logger = logging.getLogger("studydesk")
budget: ContextVar[list | None] = ContextVar("budget", default=None)

class MeteredLLM:
    def __init__(self, llm, metrics, max_calls: int = 8):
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
        start = time.perf_counter()
        try:
            result = getattr(self.llm, method)(system, prompt, extra)
        except LLMError:
            self.metrics.add("llm_failures")
            raise
        tokens = (len(system) + len(prompt) + len(result.model_dump_json())) // 4
        self.metrics.add("llm_calls"); self.metrics.add("estimated_tokens", tokens)
        logger.info("llm %s ms=%.0f est_tokens=%s", method, (time.perf_counter() - start) * 1000, tokens)
        return result

    def structured(self, system, prompt, schema):
        return self._call("structured", system, prompt, schema)

    def choose_tool(self, system, prompt, tools):
        return self._call("choose_tool", system, prompt, tools)
