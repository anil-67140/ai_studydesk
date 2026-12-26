"""Fallback model, response cache, rate limiter and counters (all in memory)."""
import logging
import threading
import time
from collections import Counter, OrderedDict, deque

from app.llm import LLM, ChatModel, LLMError

logger = logging.getLogger("studydesk")


class Metrics:
    def __init__(self):
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def add(self, name: str, value: float = 1) -> None:
        with self._lock:
            self._counts[name] += value

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._counts)


class FallbackLLM:
    """Use the primary model. If a chat call fails, try the backup.

    Embeddings always use the primary, because vectors from two models cannot be mixed.
    """

    def __init__(self, primary: LLM, backup: ChatModel | None, metrics: Metrics):
        self.primary, self.backup, self.metrics = primary, backup, metrics

    def embed_documents(self, texts):
        return self.primary.embed_documents(texts)

    def embed_query(self, text):
        return self.primary.embed_query(text)

    def _call(self, method: str, *args):
        try:
            return getattr(self.primary, method)(*args)
        except LLMError as error:
            if self.backup is None:
                raise
            logger.warning("Primary model failed, using backup: %s", error)
            self.metrics.add("fallbacks")
            return getattr(self.backup, method)(*args)

    def structured(self, system, prompt, schema):
        return self._call("structured", system, prompt, schema)

    def choose_tool(self, system, prompt, tools):
        return self._call("choose_tool", system, prompt, tools)


class TTLCache:
    def __init__(self, ttl: float, max_size: int = 200, clock=time.monotonic):
        self.ttl, self.max_size, self.clock = ttl, max_size, clock
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._items.get(key)
            if item is None or item[0] <= self.clock():
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return item[1]

    def set(self, key, value) -> None:
        if self.ttl <= 0:
            return
        with self._lock:
            self._items[key] = (self.clock() + self.ttl, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)


class RateLimiter:
    """Sliding window: at most `limit` calls per key per window."""

    def __init__(self, limit: int, window: float = 60, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._calls: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            now = self.clock()
            if len(self._calls) > 1000:  # drop idle callers
                self._calls = {
                    k: v for k, v in self._calls.items() if v and v[-1] > now - self.window
                }
            calls = self._calls.setdefault(key, deque())
            while calls and calls[0] <= now - self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            return True
