import groq
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.dependencies import get_llm
from app.graph.workflow import parse_grades
from app.retrieval.answering import NOT_FOUND, build_prompt, cite
from app.retrieval.store import Hit

HITS = [Hit(1, "a.pdf", 4, "alpha", 0.9), Hit(2, "b.txt", None, "beta", 0.8)]


class ScriptedLLM:
    """Returns the given replies in order and records every prompt."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def invoke(self, messages):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        if not self.replies:
            raise AssertionError(f"Unexpected LLM call #{len(self.prompts)}")
        return AIMessage(self.replies.pop(0))


@pytest.mark.parametrize(
    "reply, text, cited",
    [
        ("Alpha [1].", "Alpha [1].", [1]),
        ("Both [1, 2].", "Both [1][2].", [1, 2]),
        ("Beta 【2†L1-L3】.", "Beta [2].", [2]),
        ("Real [2], invented [7].", "Real [2], invented .", [2]),
    ],
)
def test_citations(reply, text, cited):
    result = cite(reply, HITS)

    assert result.found
    assert result.answer == text
    assert [s.id for s in result.sources] == cited


def test_partial_answer_mentioning_not_found_is_kept():
    reply = "Alpha is 4 [1]. The training time is not found in the sources."

    result = cite(reply, HITS)

    assert result.found and result.answer == reply


@pytest.mark.parametrize(
    "reply", [NOT_FOUND, "not found in the sources [1]", "No citation here.", "Invented [9].", ""]
)
def test_ungrounded_replies_are_not_returned(reply):
    result = cite(reply, HITS)

    assert (result.answer, result.found, result.sources) == (NOT_FOUND, False, [])


def test_prompt_numbers_sources_and_pages():
    prompt = build_prompt("why?", HITS)

    assert "[1] (a.pdf, page 4)" in prompt
    assert "[2] (b.txt)" in prompt


@pytest.mark.parametrize(
    "reply, expected",
    [("[1, 3]", [1, 3]), ("Relevant: [2]", [2]), ("[]", []), ("[9, 1]", [1]), ("none", None)],
)
def test_parse_grades(reply, expected):
    assert parse_grades(reply, 3) == expected


def client_with(make_app, settings, llm, min_score=-1.0, grade=True):
    settings.min_score = min_score
    settings.grade_chunks = grade
    app = make_app()
    app.dependency_overrides[get_llm] = lambda: llm
    return TestClient(app)


def ingest(client, name="notes.txt", text=b"FAISS stores vectors."):
    assert client.post("/ingest", files={"file": (name, text)}).status_code == 201


def ask(client, question, session_id=None):
    body = {"question": question}
    if session_id:
        body["session_id"] = session_id
    response = client.post("/query", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_query_returns_cited_answer(make_app, settings):
    llm = ScriptedLLM("[1]", "Vectors [1].")
    client = client_with(make_app, settings, llm)
    ingest(client)

    body = ask(client, "What does FAISS store?")

    assert body["found"] is True
    assert body["answer"] == "Vectors [1]."
    assert body["sources"][0]["document"] == "notes.txt"
    assert body["session_id"]
    assert body["search_query"] == "What does FAISS store?"


def test_grading_drops_irrelevant_chunks(make_app, settings):
    llm = ScriptedLLM("[2]", "Answer [1].")
    client = client_with(make_app, settings, llm)
    ingest(client)
    ingest(client, "other.txt", b"Something unrelated.")

    body = ask(client, "question")

    # Only the chunk the grader kept is sent to the answer step, numbered [1].
    assert body["answer"] == "Answer [1]."
    assert len(body["sources"]) == 1
    assert llm.prompts[1].count("\n[") == 1


def test_unparsable_grade_keeps_all_chunks(make_app, settings):
    llm = ScriptedLLM("not sure", "Answer [1][2].")
    client = client_with(make_app, settings, llm)
    ingest(client)
    ingest(client, "other.txt", b"Something unrelated.")

    assert len(ask(client, "question")["sources"]) == 2


def test_no_relevant_chunks_retries_once_then_not_found(make_app, settings):
    llm = ScriptedLLM("[]", "alternative query", "[]")
    client = client_with(make_app, settings, llm)
    ingest(client)

    body = ask(client, "question")

    assert (body["answer"], body["found"]) == (NOT_FOUND, False)
    assert body["search_query"] == "alternative query"
    assert llm.replies == []  # grade, reformulate, grade; no answer call


def test_without_grading_the_answer_step_sees_all_chunks(make_app, settings):
    llm = ScriptedLLM("Answer [2].")  # one call: no grader
    client = client_with(make_app, settings, llm, grade=False)
    ingest(client)
    ingest(client, "other.txt", b"Something unrelated.")

    body = ask(client, "question")

    assert body["found"] and len(llm.prompts) == 1
    assert "[1]" in llm.prompts[0] and "[2]" in llm.prompts[0]


def test_not_found_answer_triggers_one_reformulated_retry(make_app, settings):
    llm = ScriptedLLM("Not found in the sources.", "better query", "Found it [1].")
    client = client_with(make_app, settings, llm, grade=False)
    ingest(client)

    body = ask(client, "vague question")

    assert body["found"] and body["answer"] == "Found it [1]."
    assert body["search_query"] == "better query"


def test_retry_happens_only_once(make_app, settings):
    llm = ScriptedLLM("Not found in the sources.", "better query", "Not found in the sources.")
    client = client_with(make_app, settings, llm, grade=False)
    ingest(client)

    body = ask(client, "vague question")

    assert body["found"] is False and llm.replies == []


def test_empty_index_skips_the_llm(make_app, settings):
    client = client_with(make_app, settings, ScriptedLLM())

    body = ask(client, "anything")

    assert (body["answer"], body["found"], body["sources"]) == (NOT_FOUND, False, [])


def test_weak_scores_retry_with_reformulated_query(make_app, settings):
    llm = ScriptedLLM("reworded")
    client = client_with(make_app, settings, llm, min_score=1.0)
    ingest(client)

    body = ask(client, "anything")

    assert body["found"] is False
    assert len(llm.prompts) == 1  # only the reformulation; nothing to grade or answer


def test_follow_up_is_rewritten_with_history(make_app, settings):
    llm = ScriptedLLM(
        "[1]", "FAISS stores vectors [1].",  # turn 1: grade, answer
        "How does FAISS store vectors?", "[1]", "In an index [1].",  # turn 2: rewrite, grade, answer
    )
    client = client_with(make_app, settings, llm)
    ingest(client)

    first = ask(client, "What does FAISS store?")
    second = ask(client, "How does it store them?", first["session_id"])

    assert second["session_id"] == first["session_id"]
    assert second["search_query"] == "How does FAISS store vectors?"
    assert "What does FAISS store?" in llm.prompts[2]  # history reached the rewriter


def test_sessions_persist_across_restart(make_app, settings):
    llm = ScriptedLLM("[1]", "Vectors [1].")
    client = client_with(make_app, settings, llm)
    ingest(client)
    session_id = ask(client, "What does FAISS store?", "my-session")["session_id"]

    restarted = TestClient(make_app())
    history = restarted.get(f"/sessions/{session_id}")

    assert history.status_code == 200
    [turn] = history.json()["turns"]
    assert turn["question"] == "What does FAISS store?"
    assert turn["answer"] == "Vectors [1]."
    assert turn["sources"][0]["document"] == "notes.txt"


def test_separate_sessions_do_not_share_history(make_app, settings):
    llm = ScriptedLLM("[1]", "A [1].", "[1]", "B [1].")
    client = client_with(make_app, settings, llm)
    ingest(client)

    ask(client, "first", "one")
    ask(client, "second", "two")  # no rewrite call: session "two" has no history

    assert len(client.get("/sessions/one").json()["turns"]) == 1
    assert len(client.get("/sessions/two").json()["turns"]) == 1


def test_list_sessions_newest_first(make_app, settings):
    llm = ScriptedLLM("[1]", "A [1].", "[1]", "B [1].", "rewritten", "[1]", "C [1].")
    client = client_with(make_app, settings, llm)
    ingest(client)
    ask(client, "first question", "one")
    ask(client, "second question", "two")
    ask(client, "follow-up", "one")

    sessions = client.get("/sessions").json()

    assert [s["session_id"] for s in sessions] == ["one", "two"]
    assert sessions[0] | {"updated_at": None} == {
        "session_id": "one", "title": "first question", "turns": 2, "updated_at": None
    }
    assert client.get("/sessions?limit=1").json()[0]["session_id"] == "one"


def test_failed_turn_leaves_no_listed_session(make_app, settings):
    class Failing:
        def invoke(self, messages):
            response = httpx.Response(500, request=httpx.Request("POST", "https://api.groq.com"))
            raise groq.APIStatusError("down", response=response, body=None)

    client = client_with(make_app, settings, Failing())
    ingest(client)
    assert client.post("/query", json={"question": "q", "session_id": "broken"}).status_code == 502

    assert client.get("/sessions").json() == []


def test_delete_session(make_app, settings):
    client = client_with(make_app, settings, ScriptedLLM("[1]", "A [1]."))
    ingest(client)
    ask(client, "q", "gone")

    assert client.delete("/sessions/gone").status_code == 204
    assert client.get("/sessions/gone").status_code == 404
    assert client.delete("/sessions/gone").status_code == 404


def test_unknown_and_invalid_session_ids(client):
    assert client.get("/sessions/nope").status_code == 404
    assert client.get("/sessions/bad%20id!").status_code == 422


@pytest.mark.parametrize("error, status", [(groq.RateLimitError, 429), (groq.APIStatusError, 502)])
def test_llm_errors(make_app, settings, error, status):
    request = httpx.Request("POST", "https://api.groq.com")

    class Failing:
        def invoke(self, messages):
            raise error("provider detail", response=httpx.Response(status, request=request), body=None)

    client = client_with(make_app, settings, Failing())
    ingest(client)

    response = client.post("/query", json={"question": "anything", "session_id": "s"})

    assert response.status_code == status
    assert "provider detail" not in response.text
    assert client.get("/sessions/s").json()["turns"] == []  # failed turns are not saved


def test_missing_key(client):
    assert client.post("/query", json={"question": "anything"}).status_code == 503


@pytest.mark.parametrize(
    "body",
    [{}, {"question": "   "}, {"question": "q", "top_k": 0}, {"question": "q", "session_id": "a b"}],
)
def test_invalid_query(make_app, settings, body):
    client = client_with(make_app, settings, ScriptedLLM())

    assert client.post("/query", json=body).status_code == 422
