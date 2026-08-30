import contextvars
import logging
import os
import time
import uuid
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

load_dotenv()  # populate os.environ from .env before any route reads it

from api.routes.chat import router
from api.routes.dashboard import router as dashboard_router

# Request ID: one value per in-flight request, readable from any logger anywhere
# in the call stack (chat.py included) without threading it through function args.
request_id_var = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_var.get()
        return True


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s",
)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(RequestIdFilter())

# uvicorn's own access log duplicates the "method path -> status" line our
# middleware already logs (with request_id + timing) — keep one source of truth.
logging.getLogger("uvicorn.access").disabled = True

logger = logging.getLogger(__name__)

# Paths hit by monitors/browsers on every load — demote to DEBUG so INFO-level
# logs (the default) don't fill up with health-check noise.
QUIET_PATHS = {"/health", "/", "/docs", "/openapi.json", "/redoc"}

# Rendered by Swagger UI (/docs) as the top-level "Modules" table — matches
# each router's tags=[...] (api/routes/chat.py) or per-route tags= (below).
TAGS_METADATA = [
    {
        "name": "Chat",
        "description": (
            "AI-powered chat completions over company HR policy (`knowledge_base.txt`), via a "
            "two-agent RAG pipeline — Data Retriever then Report Generator, coordinated by a "
            "supervisor agent. Supports streaming (SSE) and multi-turn conversations with "
            "session memory (checkpointed to disk)."
        ),
    },
    {
        "name": "System",
        "description": "Health check and service status.",
    },
    {
        "name": "Dashboard",
        "description": "Read-only monitoring over agents/memory/runs.jsonl — see /dashboard for the UI.",
    },
]

app = FastAPI(
    title="BBLAgent API",
    description=(
        "**BBL Assistant** — an agentic RAG HR policy assistant for Bangkok Bank (BBL). "
        "A supervisor agent hands off between a Data Retriever (semantic search over "
        "`knowledge_base.txt`, with relevance grading and query rewriting) and a Report "
        "Generator (synthesizes a polished, non-redundant answer)."
    ),
    version="1.0.0",
    openapi_tags=TAGS_METADATA,
)
app.state.start_time = datetime.now()

app.add_middleware(
    CORSMiddleware,
    # ponytail: open for the test/demo; restrict to the real frontend origin(s) before prod
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    req_id = uuid.uuid4().hex[:8]
    token = request_id_var.set(req_id)
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    level = logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO
    logger.log(level, "%s %s -> %s (%.1fms)", request.method, request.url.path, response.status_code, elapsed_ms)
    request_id_var.reset(token)  # after logging: the streamed body runs in its own copied task context
    response.headers["X-Request-ID"] = req_id
    return response


# Standard error shape for every failure mode: {"error": {"code": ..., "message": ...}}
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.status_code, "message": exc.detail}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": {"code": 422, "message": "Invalid request", "details": exc.errors()}},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": {"code": 500, "message": "Internal server error"}},
    )


@app.get("/", include_in_schema=False)
async def root():
    """Service discovery endpoint. Returns available documentation and health check URLs."""
    return {
        "message": "Welcome to BBLAgent API",
        "docs": "/docs",
        "redoc": "/redoc",
        "dashboard": "/dashboard",
        "version": "1.0.0",
        "status": "ready",
    }


@app.get("/health", status_code=status.HTTP_200_OK, tags=["System"])
async def health_check():
    """Liveness/readiness probe. Returns service status, uptime, and LLM config presence."""
    uptime = datetime.now() - app.state.start_time

    # ponytail: checks env-var presence only, not a live call to Azure — keeps the probe fast/free
    llm_configured = bool(os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"))

    return {
        "status": "online" if llm_configured else "degraded",
        "timestamp": datetime.now().isoformat(),
        "uptime": str(uptime),
        "environment": os.getenv("ENVIRONMENT", "development"),
    }


app.include_router(router)
app.include_router(dashboard_router)
