"""Redis versions of the cache and rate limiter, for more than one server."""
import hashlib
import redis
from app.schemas import AskResponse

class RedisCache:
    def __init__(self, url, ttl):
        self.db, self.ttl = redis.from_url(url, socket_timeout=2), ttl

    def _key(self, key):
        return "cache:" + hashlib.sha256(repr(key).encode()).hexdigest()

    def get(self, key):
        raw = self.db.get(self._key(key))
        return AskResponse.model_validate_json(raw) if raw else None

    def set(self, key, value):
        if self.ttl > 0:
            self.db.setex(self._key(key), self.ttl, value.model_dump_json())

class RedisLimiter:
    """Fixed one-minute window."""
    def __init__(self, url, limit):
        self.db, self.limit = redis.from_url(url, socket_timeout=2), limit

    def allow(self, key):
        count = self.db.incr("rate:" + key)
        if count == 1:
            self.db.expire("rate:" + key, 60)
        return count <= self.limit
