"""End-to-end check of a running server, with real embeddings and LLM calls.

    python scripts/smoke_test.py                          # http://127.0.0.1:8000
    python scripts/smoke_test.py --url http://host:8000 --api-key KEY
    python scripts/smoke_test.py --check-session smoke-1  # after a restart: history kept?

It adds one small document and deletes it again at the end.
"""

import argparse
import statistics
import sys
import time

import httpx

DOC_NAME = "smoke-test-note.md"
DOC_TEXT = (
    "# Smoke test note\n\nThe Zephyr retrieval benchmark was created in 2031 by the Aurora lab. "
    "It contains 4,812 questions about marine biology papers, and its best reported recall@10 is 0.734."
).encode()

results: list[tuple[str, bool, str]] = []
latencies: list[float] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  - ' + detail if detail else ''}", flush=True)
    return ok


def ask(client: httpx.Client, question: str, session_id: str) -> dict:
    started = time.perf_counter()
    response = client.post("/query", json={"question": question, "session_id": session_id})
    latencies.append(time.perf_counter() - started)
    response.raise_for_status()
    return response.json()


def run(client: httpx.Client, session_id: str) -> None:
    page = client.get("/")
    check("frontend served at /", page.status_code == 200 and "Research Intelligence" in page.text)

    health = client.get("/health").json()
    check("health ok, LLM configured", health["status"] == "ok" and health["llm_configured"], health["llm_model"])

    before = client.get("/documents")
    check("list documents", before.status_code == 200, f"{len(before.json())} indexed")

    first = client.post("/ingest", files={"file": (DOC_NAME, DOC_TEXT)})
    doc = first.json()
    check("ingest file", first.status_code in (200, 201), f"{doc.get('chunk_count')} chunks")
    again = client.post("/ingest", files={"file": ("copy.md", DOC_TEXT)})
    check("duplicate detected", again.status_code == 200 and again.json()["duplicate"])

    url = client.post("/ingest", data={"url": "https://arxiv.org/pdf/1706.03762"})
    url_doc = url.json()
    check("ingest URL (arXiv PDF)", url.status_code in (200, 201), "duplicate" if url_doc.get("duplicate") else "new")

    check("unsupported type -> 415", client.post("/ingest", files={"file": ("x.png", b"x")}).status_code == 415)
    check("private URL blocked -> 400", client.post("/ingest", data={"url": "http://127.0.0.1/"}).status_code == 400)
    check("blank question -> 422", client.post("/query", json={"question": "  "}).status_code == 422)
    check("unknown session -> 404", client.get("/sessions/does-not-exist-123").status_code == 404)

    answer = ask(client, "How many questions does the Zephyr retrieval benchmark contain?", session_id)
    check(
        "answer from new document, cited",
        answer["found"] and "4,812" in answer["answer"] and answer["sources"][0]["document"] == DOC_NAME,
        answer["answer"][:120],
    )
    follow = ask(client, "Who created it, and when?", session_id)
    check(
        "follow-up resolved from history",
        follow["found"] and "Aurora" in follow["answer"],
        f"rewritten to: {follow['search_query']!r}",
    )
    paper = ask(client, "How many attention heads does the base Transformer use?", session_id)
    check(
        "answer from arXiv corpus",
        paper["found"] and "8" in paper["answer"] and any("1706.03762" in s["document"] for s in paper["sources"]),
        paper["answer"][:120],
    )
    missing = ask(client, "What is the best recipe for banana bread?", session_id)
    check("off-topic -> not found", not missing["found"] and not missing["sources"], missing["answer"])

    history = client.get(f"/sessions/{session_id}").json()
    check("session history stored", len(history["turns"]) >= 4, f"{len(history['turns'])} turns")

    deleted = client.delete(f"/documents/{doc['id']}")
    check("delete document", deleted.status_code == 204)
    gone = ask(client, "How many questions does the Zephyr retrieval benchmark contain?", "smoke-after-delete")
    check("deleted document no longer used", not any(s["document"] == DOC_NAME for s in gone["sources"]))
    client.delete("/sessions/smoke-after-delete")
    if url.status_code == 201:  # leave the index as it was
        client.delete(f"/documents/{url_doc['id']}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # model answers contain non-ASCII characters
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--session", default="smoke-1")
    parser.add_argument("--check-session", help="only check that this session's history exists")
    args = parser.parse_args()

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    with httpx.Client(base_url=args.url, headers=headers, timeout=180) as client:
        if args.check_session:
            response = client.get(f"/sessions/{args.check_session}")
            turns = len(response.json().get("turns", [])) if response.status_code == 200 else 0
            check("session survived restart", turns > 0, f"{turns} turns")
        else:
            client.delete(f"/sessions/{args.session}")  # start clean
            run(client, args.session)

    passed = sum(ok for _, ok, _ in results)
    print(f"\n{passed}/{len(results)} checks passed")
    if latencies:
        print(
            f"/query latency: median {statistics.median(latencies):.1f}s, "
            f"max {max(latencies):.1f}s over {len(latencies)} questions"
        )
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
