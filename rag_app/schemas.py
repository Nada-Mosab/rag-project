from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    source: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    keyword_score: float = 0.0


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str