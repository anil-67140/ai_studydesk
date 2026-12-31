"""FastAPI application. Run with: uvicorn app.main:create_app --factory"""
import json
import logging
import secrets
import time
import uuid
import jwt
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
from app.schemas import Credentials, AgentRequest, AgentResponse, AskRequest, AskResponse, StudyPlan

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

    secret = settings.jwt_secret.get_secret_value()
    if secret and (len(secret) < 32 or not settings.database_url):
        raise RuntimeError("Accounts need DATABASE_URL and a JWT_SECRET of 32+ characters.")
    if settings.redis_url:
        from app.shared import RedisCache, RedisLimiter
        limiter = RedisLimiter(settings.redis_url, settings.rate_limit_per_minute)
        cache = RedisCache(settings.redis_url, settings.cache_ttl_seconds)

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
        if secret:  # accounts replace the shared key
            if request.url.path.startswith("/auth/") or (
                expected_key and secrets.compare_digest((key or "").encode(), expected_key.encode())):
                return
            current_user(request)
            return
        if expected_key and not secrets.compare_digest((key or "").encode(), expected_key.encode()):
            raise HTTPException(401, "Missing or wrong API key.")

    def current_user(request: Request) -> str:
        if not secret:
            return "local"
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        try:
            return jwt.decode(token, secret, algorithms=["HS256"])["sub"]
        except jwt.InvalidTokenError:
            raise HTTPException(401, "Log in first.")

    @app.post("/auth/{action}", dependencies=[Depends(protect)])
    def auth(action: str, body: Credentials, request: Request):
        store = request.app.state.services.plans
        if not secret or action not in ("register", "login"):
            raise HTTPException(404, "Not available")
        if action == "register" and not store.register(body.username, body.password):
            raise HTTPException(409, "Username taken")
        if not store.verify(body.username, body.password):
            raise HTTPException(401, "Wrong username or password")
        claims = {"sub": body.username, "exp": int(time.time()) + 3600}
        return {"access_token": jwt.encode(claims, secret, algorithm="HS256")}

    @app.post("/resume/{thread_id}", response_model=AgentResponse, dependencies=[Depends(protect)])
    def resume_run(thread_id: str, request: Request, user: str = Depends(current_user)):
        result = request.app.state.services.agents.retry(thread_id, user)
        if result is None:
            raise HTTPException(404, "Nothing to resume")
        return result

    @app.post("/approvals/{thread_id}", response_model=AgentResponse, dependencies=[Depends(protect)])
    def approve(thread_id: str, approved: bool, request: Request, user: str = Depends(current_user)):
        result = request.app.state.services.agents.resume(thread_id, approved, user)
        if result is None:
            raise HTTPException(404, "Nothing to approve")
        return result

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
        body = {"detail": UNAVAILABLE, "thread_id": getattr(error, "thread_id", None)}
        return JSONResponse(body, status_code=503)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/config")
    def config() -> dict:
        return {"accounts": bool(secret)}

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
    def agent(body: AgentRequest, request: Request, user: str = Depends(current_user)) -> AgentResponse:
        check_input(body.message)
        return request.app.state.services.agents.run(body.message, user)

    @app.post("/agent/stream", dependencies=[Depends(protect)])
    def agent_stream(body: AgentRequest, request: Request, user: str = Depends(current_user)):
        check_input(body.message)
        agents = request.app.state.services.agents

        def events():
            try:
                for kind, value in agents.stream(body.message, user):
                    data = value if kind == "step" else value.model_dump()
                    yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
            except LLMError as error:
                logger.error("%s", error)
                yield f"event: error\ndata: {json.dumps(UNAVAILABLE)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/plans", response_model=list[StudyPlan], dependencies=[Depends(protect)])
    def plans(request: Request, user: str = Depends(current_user)):
        return request.app.state.services.plans.list(user)

    return app
