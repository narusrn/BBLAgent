from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str
    stream: bool = True


class ChatResponse(BaseModel):
    answer: str
