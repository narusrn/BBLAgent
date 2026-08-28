from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    stream: bool = True
    session_id: str | None = Field(
        None,
        description=(
            "Reuse the session_id from a previous response to continue that "
            "conversation's memory. Omit it for a fresh, isolated session — "
            "the server generates one and returns it (session_id "
            "field on ChatResponse, or a `session` SSE event when streaming)."
        ),
    )


class ChatResponse(BaseModel):
    answer: str
    session_id: str = Field(..., description="Pass this back on your next request to continue this conversation.")


# SSE event payloads (documentation + shape reference; not sent through FastAPI's
# response_model since the endpoint streams raw "data: ...\n\n" text).
class SSESessionEvent(BaseModel):
    type: Literal["session"] = "session"
    session_id: str  # always the first event — save it to continue this conversation


class SSEStatusEvent(BaseModel):
    type: Literal["status"] = "status"
    status: Literal["thinking", "calling_tool", "retrieving", "generating"]
    tool: str | None = None  # present when status == "calling_tool"


class SSEContentEvent(BaseModel):
    type: Literal["content"] = "content"
    content: str


class SSEUsageEvent(BaseModel):
    type: Literal["usage"] = "usage"
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency: float  # seconds, wall-clock for the whole request


class SSEErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str
