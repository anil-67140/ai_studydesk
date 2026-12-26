"""FastAPI application. Run with: uvicorn app.main:create_app --factory"""
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.factory import Services, build_services
from app.guard import looks_like_injection
from app.llm import LLMError
from app.reliability import RateLimiter, TTLCache
from app.schemas import AgentRequest, AgentResponse, AskRequest, AskResponse, StudyPlan

logger = logging.getLogger("studydesk")
PAGE = Path(__file__).parent / "static" / "index.html"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
UNAVAILABLE = "The model service is unavailable. Try again."


def create_app(services: Services | None = None, settings: Settings | None = None) -> FastAPI:
    """Tests pass their own services and settings."""
    settings = settings or Settings()
    expected_key = settings.app_api_key.get_secret_value()
    if settings.require_auth and not expected_key:
        raise RuntimeError("REQUIRE_AUTH is on but APP_API_KEY is empty.")
    limiter = RateLimiter(settings.rate_limit_per_minute)
    cache = TTLCache(settings.cache_ttl_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(settings)
        yield
        if services is None:
            app.state.services.close()

    app = FastAPI(title="StudyDesk AI", version="1.0.0", lifespan=lifespan)

    def protect(request: Request, key: str | None = Security(api_key_header)) -> None:
        # Limit first, so that guessing keys is also slowed down.
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(429, "Too many requests. Wait a minute.", {"Retry-After": "60"})
        if expected_key and not secrets.compare_digest((key or "").encode(), expected_key.encode()):
            raise HTTPException(401, "Missing or wrong API key.")

    def check_input(text: str) -> None:
        if looks_like_injection(text):
            app.state.services.metrics.add("blocked_inputs")
            raise HTTPException(400, "This request was blocked by the safety filter.")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id, start = uuid.uuid4().hex[:12], time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        metrics = request.app.state.services.metrics
        metrics.add("requests")
        metrics.add("total_latency_ms", elapsed)
        if response.status_code >= 500:
            metrics.add("server_errors")
        logger.info("id=%s %s %s %.0fms", request_id, request.url.path, response.status_code, elapsed)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(LLMError)
    def model_failed(request: Request, error: LLMError):
        from fastapi.responses import JSONResponse

        logger.error("%s", error)  # details stay in the log
        return JSONResponse({"detail": UNAVAILABLE}, status_code=503)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/health")
    def health(request: Request) -> dict:
        documents = len(request.app.state.services.rag.retriever.documents)
        return {"status": "ok", "documents": documents}

    @app.get("/metrics", dependencies=[Depends(protect)])
    def metrics(request: Request) -> dict:
        return request.app.state.services.metrics.snapshot()

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(protect)])
    def ask(body: AskRequest, request: Request) -> AskResponse:
        check_input(body.question)
        state = request.app.state.services
        key = (body.question.lower(), body.top_k)
        if cached := cache.get(key):
            state.metrics.add("cache_hits")
            return cached
        result = state.rag.ask(body.question, body.top_k)
        if result.answered:
            cache.set(key, result)
        return result

    @app.post("/agent", response_model=AgentResponse, dependencies=[Depends(protect)])
    def agent(body: AgentRequest, request: Request) -> AgentResponse:
        check_input(body.message)
        return request.app.state.services.agents.run(body.message)

    @app.post("/agent/stream", dependencies=[Depends(protect)])
    def agent_stream(body: AgentRequest, request: Request):
        check_input(body.message)
        agents = request.app.state.services.agents

        def events():
            try:
                for kind, value in agents.stream(body.message):
                    data = value if kind == "step" else value.model_dump()
                    yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
            except LLMError as error:
                logger.error("%s", error)
                yield f"event: error\ndata: {json.dumps(UNAVAILABLE)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/plans", response_model=list[StudyPlan], dependencies=[Depends(protect)])
    def plans(request: Request):
        return request.app.state.services.plans.list()

    return app
