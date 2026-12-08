"""FastAPI entrypoint exposing /health, /chat, and /sessions/{session_id}/messages."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.database import SQLiteStore
from app.gateway import AllProvidersUnavailableError, LLMGateway
from app.schemas import (
    ChatMetadata,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SessionMessagesResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("lyftr.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with exact API contract."""
    cfg = settings or get_settings()
    store = SQLiteStore(cfg.sqlite_path)
    store.init_schema()
    gateway = LLMGateway(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.init_schema()
        yield
        store.close()

    application = FastAPI(
        title="Lyftr LLM Chatbot Gateway",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.store = store
    application.state.gateway = gateway

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        import json as _json

        def _safe(obj):
            if isinstance(obj, Exception):
                return str(obj)
            raise TypeError

        errors = _json.loads(_json.dumps(exc.errors(), default=_safe))
        return JSONResponse(status_code=422, content={"detail": errors})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        try:
            db_ok = store.ping()
        except Exception:
            db_ok = False
        keys_count = len(gateway.key_slots)
        if not db_ok or keys_count == 0:
            raise HTTPException(
                status_code=503,
                detail="service unhealthy: database unreachable or no API keys configured",
            )
        return HealthResponse(
            status="ok",
            keys_configured=keys_count,
            cache_enabled=gateway.cache_enabled,
        )

    @application.post("/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        x_simulate_failure: str | None = Header(default=None, alias="X-Simulate-Failure"),
    ) -> ChatResponse:
        stored_prompt, history = store.get_session_context(payload.session_id)

        effective_system_prompt = (
            payload.system_prompt
            if payload.system_prompt is not None
            else (stored_prompt if stored_prompt is not None else cfg.default_system_prompt)
        )

        llm_messages: list[dict[str, str]] = []
        if effective_system_prompt:
            llm_messages.append({"role": "system", "content": effective_system_prompt})
        llm_messages.extend(history)
        llm_messages.append({"role": "user", "content": payload.message})

        try:
            result = await gateway.complete(
                messages=llm_messages,
                simulate_failure_header=x_simulate_failure,
            )
        except AllProvidersUnavailableError as exc:
            raise HTTPException(status_code=503, detail="all providers unavailable") from exc

        metadata = ChatMetadata(
            resolution_source=result.resolution_source,
            model=result.model,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            key_id=result.key_id,
            fallback_attempts=result.fallback_attempts,
        )

        store.record_turn(
            session_id=payload.session_id,
            user_content=payload.message,
            assistant_content=result.reply,
            metadata=metadata.model_dump(),
            system_prompt=payload.system_prompt,
        )

        return ChatResponse(
            session_id=payload.session_id,
            reply=result.reply,
            metadata=metadata,
        )

    @application.get(
        "/sessions/{session_id}/messages",
        response_model=SessionMessagesResponse,
        response_model_exclude_none=True,
    )
    async def get_session_messages(session_id: str) -> SessionMessagesResponse:
        messages = store.get_session_messages(session_id)
        if messages is None:
            raise HTTPException(status_code=404, detail="session not found")
        return SessionMessagesResponse(
            session_id=session_id,
            messages=messages,
        )

    return application


app = create_app()
