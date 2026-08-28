import logging
import os
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader

from agents.runner import run as run_orchestrator
from agents.runner import stream_events as stream_events_orchestrator
from api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    SSEContentEvent,
    SSEErrorEvent,
    SSESessionEvent,
    SSEStatusEvent,
    SSEUsageEvent,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Chat"])

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str = Depends(api_key_header)) -> str:
    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "API_KEY not configured on server")
    if api_key != expected:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
    return api_key


def resolve_session_id(requested: str | None) -> str:
    """The caller owns session identity now — pass one back to continue a
    conversation's memory, omit it for a fresh, isolated one-off session.
    (Previously derived deterministically from the single shared API_KEY,
    which meant every request — unrelated questions included — piled onto
    one ever-growing shared conversation.)"""
    return requested or uuid.uuid4().hex[:16]


@router.post(
    "/chat/completion",
    summary="Create chat completion (RAG, streams by default)",
    description=(
        "Runs the two-agent RAG pipeline — a supervisor hands off to **Data Retriever** "
        "(finds relevant snippets in `knowledge_base.txt`) then **Report Generator** "
        "(synthesizes them into one answer) — and returns the result for `query`. "
        "Conversation memory is checkpointed to disk under `session_id`, so it survives "
        "a server restart.\n\n"
        "**Sessions**: pass `session_id` to continue a prior conversation (the supervisor "
        "sees prior turns and personalization notes); omit it and the server generates a "
        "fresh, isolated one, returned to you as `session_id` on `ChatResponse` or as the "
        "first SSE event (`{\"type\": \"session\", \"session_id\": \"...\"}`) — save it if you "
        "want to continue this conversation next time.\n\n"
        "When `stream=true` (default) the response is **Server-Sent Events**, forwarding "
        "the supervisor LLM's real per-token output as it's generated (not buffered):\n\n"
        "| type | payload | meaning |\n"
        "|------|---------|---------|\n"
        "| `session` | `{\"type\": \"session\", \"session_id\": \"...\"}` | Always first — save this to continue the conversation |\n"
        "| `status` | `{\"type\": \"status\", \"status\": \"thinking\"}` | Supervisor is deciding what to do |\n"
        "| `status` | `{\"type\": \"status\", \"status\": \"calling_tool\", \"tool\": \"...\"}` | Supervisor is handing off to an agent |\n"
        "| `status` | `{\"type\": \"status\", \"status\": \"retrieving\"}` | Data Retriever has run |\n"
        "| `status` | `{\"type\": \"status\", \"status\": \"generating\"}` | Producing the final answer |\n"
        "| `content` | `{\"type\": \"content\", \"content\": \"...\"}` | A chunk of the final answer |\n"
        "| `usage` | `{\"type\": \"usage\", \"input_tokens\": ..., \"output_tokens\": ..., \"total_tokens\": ..., \"latency\": ...}` | Sent once, right before `[DONE]` |\n"
        "| `error` | `{\"type\": \"error\", \"message\": \"...\"}` | A mid-stream failure (headers were already sent, so this replaces a 502) |\n"
        "| — | `[DONE]` | Stream has ended (always sent, success or error) |\n\n"
        "When `stream=false`, a single JSON `ChatResponse` is returned instead — no SSE."
    ),
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": "SSE stream of chat events (stream=true) or a JSON ChatResponse (stream=false).",
            "content": {
                "text/event-stream": {
                    "schema": {
                        "title": "SSE Event",
                        "anyOf": [
                            {
                                "title": "SSESessionEvent",
                                "type": "object",
                                "properties": SSESessionEvent.model_json_schema()["properties"],
                            },
                            {
                                "title": "SSEStatusEvent",
                                "type": "object",
                                "properties": SSEStatusEvent.model_json_schema()["properties"],
                            },
                            {
                                "title": "SSEContentEvent",
                                "type": "object",
                                "properties": SSEContentEvent.model_json_schema()["properties"],
                            },
                            {
                                "title": "SSEUsageEvent",
                                "type": "object",
                                "properties": SSEUsageEvent.model_json_schema()["properties"],
                            },
                            {
                                "title": "SSEErrorEvent",
                                "type": "object",
                                "properties": SSEErrorEvent.model_json_schema()["properties"],
                            },
                        ],
                        "description": "Each SSE `data:` line contains one of these event types.",
                    },
                    "examples": {
                        "session_event": {
                            "summary": "First event — save session_id to continue this conversation",
                            "value": 'data: {"type": "session", "session_id": "a1b2c3d4e5f6a7b8"}\n\n',
                        },
                        "status_event": {
                            "summary": "Data Retriever running",
                            "value": 'data: {"type": "status", "status": "retrieving"}\n\n',
                        },
                        "content_event": {
                            "summary": "Answer text chunk",
                            "value": 'data: {"type": "content", "content": "International travel requires manager approval "}\n\n',
                        },
                        "done": {
                            "summary": "Stream finished",
                            "value": "data: [DONE]\n\n",
                        },
                    },
                },
                "application/json": {
                    "examples": {
                        "non_stream": {
                            "summary": "stream=false response",
                            "value": {
                                "answer": "International travel requires manager approval...",
                                "session_id": "a1b2c3d4e5f6a7b8",
                            },
                        }
                    }
                },
            },
        },
        401: {"description": "Missing or invalid X-API-Key header."},
        422: {"description": "Invalid request body (e.g. empty query)."},
        502: {
            "description": (
                "The RAG pipeline failed to produce a response. Only possible when "
                "stream=false — once an SSE stream has started, a failure becomes an "
                "`error` event instead (a 200 response can no longer become a 502)."
            )
        },
    },
)
async def chat_completion(request: ChatRequest, api_key: str = Depends(require_api_key)):
    session_id = resolve_session_id(request.session_id)
    logger.info("chat_completion query=%r stream=%s session=%s", request.query, request.stream, session_id)
    if request.stream:
        # agents.runner.stream_events() does everything: SSE shaping (session
        # event included), error handling, [DONE] — this just receives its
        # lines and sends them.
        return StreamingResponse(stream_events_orchestrator(request.query, session_id), media_type="text/event-stream")
    try:
        result = await run_orchestrator(request.query, session_id)
        return ChatResponse(answer=result["answer"], session_id=session_id)
    except Exception:
        logger.exception("chat_completion failed query=%r session=%s", request.query, session_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Failed to generate a response")
