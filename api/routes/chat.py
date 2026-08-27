import asyncio
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter()

# ponytail: fixed placeholder until agents.orchestrator (retriever -> reporter) is wired in
FIXED_ANSWER = "This is a placeholder answer. The RAG agents are not connected yet."


async def _fake_stream(query: str):
    logger.info("stream start query=%r", query)
    for word in FIXED_ANSWER.split():
        yield f"data: {word}\n\n"
        await asyncio.sleep(0.05)
    yield "data: [DONE]\n\n"
    logger.info("stream done query=%r", query)


@router.post("/api/v1/chat/completion")
async def chat_completion(request: ChatRequest):
    logger.info("chat_completion query=%r stream=%s", request.query, request.stream)
    if request.stream:
        return StreamingResponse(_fake_stream(request.query), media_type="text/event-stream")
    return ChatResponse(answer=FIXED_ANSWER)
