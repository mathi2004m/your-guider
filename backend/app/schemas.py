"""Request / response models for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    id: str
    name: str
    chunks: int
    seeded: bool = False


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=12)


class Citation(BaseModel):
    """One retrieved passage handed to the LLM, numbered as it appears in the prompt."""

    id: int
    doc_id: str
    doc_name: str
    page: int | None = None
    section: str | None = None
    snippet: str
    cited: bool  # the answer actually references this passage
    verified: bool  # ...and the claim it supports was checked against the text
    support: float  # best claim-to-passage support score (0-1)
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float


class ChatResponse(BaseModel):
    status: Literal["answered", "not_found"]
    answer: str
    grounded: bool
    citations: list[Citation]
    warnings: list[str] = Field(default_factory=list)
    standalone_question: str | None = None
    latency_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    llm: str
    llm_ready: bool
    documents: int
    chunks: int
    uploads_enabled: bool
