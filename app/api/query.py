import logging
import uuid

import groq
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.api.dependencies import get_graph
from app.config import Settings, get_settings
from app.graph.workflow import config_for
from app.memory.sessions import SESSION_ID_PATTERN

router = APIRouter()
logger = logging.getLogger(__name__)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class SourceOut(BaseModel):
    id: int
    document_id: int
    document: str
    page: int | None
    snippet: str
    score: float


class QueryOut(BaseModel):
    answer: str
    found: bool
    sources: list[SourceOut]
    session_id: str
    search_query: str  # the question after rewriting with the conversation history


@router.post("/query", response_model=QueryOut)
def query(
    body: Query,
    settings: Settings = Depends(get_settings),
    graph=Depends(get_graph),
):
    session_id = body.session_id or uuid.uuid4().hex
    try:
        state = graph.invoke(
            {"question": body.question, "top_k": body.top_k or settings.top_k},
            config_for(session_id),
        )
    except groq.RateLimitError as exc:
        raise HTTPException(429, "LLM rate limit reached; try again shortly") from exc
    except groq.GroqError as exc:
        # Log the detail; don't send provider error text to the client.
        logger.exception("Groq request failed")
        raise HTTPException(502, "The LLM request failed") from exc
    turn = state["result"]
    return QueryOut(
        answer=turn["answer"],
        found=turn["found"],
        sources=turn["sources"],
        session_id=session_id,
        search_query=turn["search_query"],
    )
