from fastapi import APIRouter, Depends, HTTPException, Path, Query
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from app.api.dependencies import get_checkpointer
from app.api.query import SourceOut
from app.memory.sessions import SESSION_ID_PATTERN, delete_session, get_history, list_sessions

router = APIRouter()

SessionId = Path(pattern=SESSION_ID_PATTERN)


class TurnOut(BaseModel):
    question: str
    search_query: str
    answer: str
    found: bool
    sources: list[SourceOut]
    created_at: str


class SessionOut(BaseModel):
    session_id: str
    turns: list[TurnOut]


class SessionSummary(BaseModel):
    session_id: str
    title: str  # the first question
    turns: int
    updated_at: str


@router.get("/sessions", response_model=list[SessionSummary])
def all_sessions(
    limit: int = Query(default=100, ge=1, le=1000),
    checkpointer: SqliteSaver = Depends(get_checkpointer),
):
    return list_sessions(checkpointer, limit)


@router.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: str = SessionId, checkpointer: SqliteSaver = Depends(get_checkpointer)):
    turns = get_history(checkpointer, session_id)
    if turns is None:
        raise HTTPException(404, "Session not found")
    return SessionOut(session_id=session_id, turns=turns)


@router.delete("/sessions/{session_id}", status_code=204)
def remove_session(session_id: str = SessionId, checkpointer: SqliteSaver = Depends(get_checkpointer)):
    if not delete_session(checkpointer, session_id):
        raise HTTPException(404, "Session not found")
