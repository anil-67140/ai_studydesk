"""Optional Langfuse tracing. Does nothing when no keys are set."""
from contextlib import contextmanager

from app.config import Settings


class Tracer:
    def __init__(self, client=None):
        self.client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> "Tracer":
        secret = settings.langfuse_secret_key.get_secret_value()
        if not (settings.langfuse_public_key and secret):
            return cls()
        from langfuse import Langfuse

        return cls(
            Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=secret,
                base_url=settings.langfuse_base_url,
            )
        )

    @contextmanager
    def span(self, name: str, as_type: str = "span", **data):
        if self.client is None:
            yield None
            return
        with self.client.start_as_current_observation(
            name=name, as_type=as_type, input=data or None
        ) as observation:
            yield observation

    def flush(self) -> None:
        if self.client is not None:
            self.client.flush()
