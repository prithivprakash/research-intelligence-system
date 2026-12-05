"""Workflow state. Everything here is plain JSON so the checkpointer can store it safely."""

import operator
from typing import Annotated, TypedDict


class SourceDict(TypedDict):
    id: int
    document_id: int
    document: str
    page: int | None
    snippet: str
    score: float


class Turn(TypedDict):
    question: str
    search_query: str
    answer: str
    found: bool
    sources: list[SourceDict]
    created_at: str


class HitDict(TypedDict):
    document_id: int
    document: str
    page: int | None
    text: str
    score: float
    rerank_score: float | None


class State(TypedDict, total=False):
    # Persisted across turns: the reducer appends instead of replacing.
    history: Annotated[list[Turn], operator.add]
    # Per-turn fields, reset by every request.
    question: str
    top_k: int
    search_query: str
    hits: list[HitDict]
    attempts: int
    result: Turn
