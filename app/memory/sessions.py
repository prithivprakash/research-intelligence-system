"""Conversation memory: a LangGraph SQLite checkpointer, one thread per session."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app.graph.state import Turn
from app.graph.workflow import config_for

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def open_checkpointer(directory: Path) -> SqliteSaver:
    directory.mkdir(parents=True, exist_ok=True)
    # FastAPI runs sync endpoints in a thread pool; SqliteSaver serialises access with a lock.
    connection = sqlite3.connect(directory / "memory.db", check_same_thread=False)
    saver = SqliteSaver(connection)
    saver.setup()
    return saver


def get_history(checkpointer: SqliteSaver, session_id: str) -> list[Turn] | None:
    """Return the session's turns, or None if the session does not exist."""
    saved = checkpointer.get_tuple(config_for(session_id))
    if saved is None:
        return None
    return list(saved.checkpoint["channel_values"].get("history", []))


def delete_session(checkpointer: SqliteSaver, session_id: str) -> bool:
    if checkpointer.get_tuple(config_for(session_id)) is None:
        return False
    checkpointer.delete_thread(session_id)
    return True
