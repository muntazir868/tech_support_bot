"""
app/main.py — Production FastAPI application.

Features:
- Async lifespan for RAG startup/teardown
- CORS for configured origins
- Rate limiting via SlowAPI
- Structured request logging middleware
- /health endpoint
- /support POST endpoint
- /support/stream SSE streaming endpoint
"""
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.agent import support_bot
from app.config import settings
from app.logging_config import configure_logging, get_logger
from app.rag import init_rag, get_retriever
from app.schemas import HealthResponse, SupportRequest, SupportResponse

# ── Logging ───────────────────────────────────────────────────────────
configure_logging()
logger = get_logger(__name__)

# ── Rate limiter ──────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

# ── Lifespan (startup / shutdown) ─────────────────────────────────────



@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("app_starting", env=settings.app_env)
    await init_rag()
    logger.info("app_ready")
    yield
    logger.info("app_shutting_down")

# ── App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="TechCorp Customer Support API",
    description="Production-grade AI support agent with RAG, intent routing, and sentiment analysis.",
    version="1.0.0",
    docs_url="/docs" if not settings.is_production else None,
    redoc_url="/redoc" if not settings.is_production else None,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Request logging middleware ────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=elapsed_ms,
    )
    structlog.contextvars.unbind_contextvars("request_id")
    return response

# ── Routes ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Liveness / readiness probe."""
    try:
        get_retriever()
        rag_ready = True
    except RuntimeError:
        rag_ready = False

    return HealthResponse(
        status="ok" if rag_ready else "degraded",
        version=app.version,
        rag_ready=rag_ready,
    )


@app.post(
    "/support",
    response_model=SupportResponse,
    status_code=status.HTTP_200_OK,
    tags=["support"],
    summary="Send a customer message and receive a support response",
)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def support_endpoint(request: Request, body: SupportRequest):
    """
    Main support endpoint.

    Runs intent classification, sentiment analysis, and routes to the
    appropriate chain. Returns structured JSON.
    """
    logger.info(
        "support_request",
        session_id=body.session_id,
        message_length=len(body.message),
    )
    try:
        result = await support_bot(message=body.message, session_id=body.session_id)
        return SupportResponse(**result)
    except Exception as exc:
        logger.error("support_endpoint_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please try again.",
        ) from exc


@app.post(
    "/support/stream",
    tags=["support"],
    summary="Streaming SSE version of the support endpoint",
)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def support_stream(request: Request, body: SupportRequest):
    """
    Server-Sent Events streaming endpoint.
    
    Yields tokens as they're generated. The final SSE event contains
    full metadata (intent, sentiment, escalated).
    
    Client-side: use EventSource or fetch with ReadableStream.
    """
    logger.info("stream_request", session_id=body.session_id)

    async def event_generator():
        try:
            result = await support_bot(message=body.message, session_id=body.session_id)
            # Stream the response text token by token (simulate streaming for now)
            # In full streaming mode, you'd use astream() directly on the chain
            for char in result["response"]:
                yield f"data: {char}\n\n"

            # Final metadata event
            import json
            meta = {
                "event": "done",
                "escalated": result["escalated"],
                "intent": result["intent"],
                "sentiment": result["sentiment"],
                "session_id": result["session_id"],
            }
            yield f"data: [DONE] {json.dumps(meta)}\n\n"
        except Exception as exc:
            logger.error("stream_error", error=str(exc))
            yield "data: [ERROR] An error occurred.\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


# ── Entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=not settings.is_production,
        log_level=settings.log_level.lower(),
        workers=1 if not settings.is_production else 4,
    )
