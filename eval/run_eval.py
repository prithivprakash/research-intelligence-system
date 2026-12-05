"""Evaluate retrieval and answers on eval/questions.jsonl.

    python eval/run_eval.py --split dev                    # tune on this
    python eval/run_eval.py --split test                   # held-out: report this
    python eval/run_eval.py --split all --retrieval-only   # fast, no LLM calls
    python eval/run_eval.py --split test --resume eval/results/test-....json   # after a stop

Metrics
  retrieval hit rate  an expected source is in the top-k chunks (answerable questions)
  MRR                 mean reciprocal rank of the first chunk from an expected source
  evidence recall     a top-k chunk contains the answer's key text (the question's
                      "evidence" strings), i.e. the right passage, not just the right paper
  answer relevance    LLM judge scores the answer against the reference, 1-5; >= 4 counts
                      as relevant. An answerable question answered "not found" scores 1.
  groundedness        LLM judge: are the answer's claims supported by the cited chunks?
                      (1 supported, 0.5 partly, 0 not), over answers that were given
  A judge reply that can't be parsed is retried, then left out of the averages.
  If the LLM's rate limit stops the run, partial results are saved; continue with --resume.
  not-found accuracy  unanswerable questions answered "not found"

Run with the API server stopped (single-process store). Results go to eval/results/.
"""

import argparse
import json
import sys
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import groq
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage

from common import build_llm, build_service
from app.config import get_settings
from app.graph.workflow import build_graph
from app.retrieval.retriever import CrossEncoderReranker, Retriever

HERE = Path(__file__).resolve().parent

RELEVANCE_PROMPT = """You grade answers to questions about research papers.
Compare the candidate answer with the reference answer. Score 1-5:
5 = correct and complete; 4 = correct, missing minor details; 3 = partly correct;
2 = mostly wrong or irrelevant; 1 = wrong, or declines to answer.
Ignore citation markers like [1]. Reply with only JSON: {"score": <1-5>, "reason": "<short>"}"""

GROUNDED_PROMPT = """You check whether an answer is supported by its sources.
Reply with only JSON: {"verdict": "supported" | "partial" | "unsupported", "reason": "<short>"}
supported = every factual claim is stated in or directly implied by the sources;
partial = some claims are not supported; unsupported = the main claim is not supported."""

GROUNDED_SCORES = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}


def load_questions(split: str) -> list[dict]:
    with open(HERE / "questions.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    return [q for q in questions if split == "all" or q["split"] == split]


def judge(llm, system: str, user: str, field: str, allowed) -> dict | None:
    """Return the judge's JSON, or None if two replies had no valid `field`."""
    for _ in range(2):
        reply = str(llm.invoke([SystemMessage(system), HumanMessage(user)]).content)
        match = re.search(r"\{.*\}", reply, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        if data.get(field) in allowed:
            return data
    return None


def matches(document: str, sources: list[str]) -> bool:
    return any(source in document for source in sources)


def evaluate_retrieval(question: dict, retriever: Retriever, top_k: int) -> dict:
    hits = retriever.retrieve(question["question"], top_k)
    ranks = [n for n, h in enumerate(hits, start=1) if matches(h.document, question["sources"])]
    evidence = [e.lower() for e in question.get("evidence", [])]
    found = any(
        matches(h.document, question["sources"]) and any(e in h.text.lower() for e in evidence)
        for h in hits
    )
    return {"hit": bool(ranks), "reciprocal_rank": 1 / ranks[0] if ranks else 0.0, "evidence": found}


def run_workflow(graph, question: str, top_k: int) -> tuple[dict, list[dict], int]:
    """Return (turn, chunks the answer was generated from, LLM tokens used)."""
    hits: list[dict] = []
    turn: dict = {}
    usage = UsageMetadataCallbackHandler()
    updates = graph.stream(
        {"question": question, "top_k": top_k}, {"callbacks": [usage]}, stream_mode="updates"
    )
    for update in updates:
        for node, values in update.items():
            if node in ("retrieve", "grade") and values and "hits" in values:
                hits = values["hits"]
            if node == "generate":
                turn = values["result"]
    tokens = sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())
    return turn, hits, tokens


def evaluate_answer(question: dict, turn: dict, hits: list[dict], judge_llm) -> dict:
    found = turn["found"]
    row: dict = {"found": found, "answer": turn["answer"], "search_query": turn["search_query"]}
    if not question["answerable"]:
        row["correct_not_found"] = not found
        return row
    if found:
        graded = judge(
            judge_llm,
            RELEVANCE_PROMPT,
            f"Question: {question['question']}\nReference answer: {question['answer']}\n"
            f"Candidate answer: {turn['answer']}",
            "score",
            {1, 2, 3, 4, 5},
        )
        row["relevance"] = graded["score"] if graded else None
        row["relevance_reason"] = graded.get("reason", "") if graded else "judge failed"
        cited = {s["id"] for s in turn["sources"]}
        sources = "\n\n".join(
            f"[{n}] {h['text']}" for n, h in enumerate(hits, start=1) if n in cited
        )
        verdict = judge(
            judge_llm,
            GROUNDED_PROMPT,
            f"Sources:\n\n{sources}\n\nAnswer: {turn['answer']}",
            "verdict",
            set(GROUNDED_SCORES),
        )
        row["grounded"] = GROUNDED_SCORES[verdict["verdict"]] if verdict else None
        row["grounded_reason"] = verdict.get("reason", "") if verdict else "judge failed"
        row["cited_expected_source"] = any(
            matches(s["document"], question["sources"]) for s in turn["sources"]
        )
    else:
        row["relevance"] = 1
    return row


def percent(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{100 * statistics.mean(values):.1f}% (n={len(values)})" if values else "n/a"


def summarise(rows: list[dict], retrieval_only: bool) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    scored = [r for r in answerable if r.get("relevance") is not None]
    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": percent([r["hit"] for r in answerable]),
        "mrr": round(statistics.mean([r["reciprocal_rank"] for r in answerable]), 3) if answerable else None,
        "evidence_recall": percent([r.get("evidence") for r in answerable]),
        "retrieval_seconds_median": statistics.median([r["retrieval_seconds"] for r in rows if "retrieval_seconds" in r])
        if any("retrieval_seconds" in r for r in rows) else None,
    }
    if retrieval_only:
        return summary
    given = [r for r in answerable if r["found"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary |= {
        "answer_relevance": percent([r["relevance"] >= 4 for r in scored]),
        "mean_relevance_score": round(statistics.mean([r["relevance"] for r in scored]), 2) if scored else None,
        "judge_failures": sum(1 for r in rows if "judge failed" in (r.get("relevance_reason"), r.get("grounded_reason"))),
        "answered_rate": percent([r["found"] for r in answerable]),
        "groundedness": percent([r["grounded"] for r in given]),
        "cited_expected_source": percent([r["cited_expected_source"] for r in given]),
        "not_found_accuracy": percent([r["correct_not_found"] for r in unanswerable]),
        "answer_tokens_per_question": round(statistics.mean([r["tokens"] for r in rows if "tokens" in r]))
        if any("tokens" in r for r in rows) else None,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG system")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--retrieval-only", action="store_true", help="skip LLM calls")
    parser.add_argument("--grade", action="store_true", help="enable LLM chunk grading")
    parser.add_argument("--dense-only", action="store_true", help="vector search without keywords")
    parser.add_argument("--no-rerank", action="store_true", help="skip cross-encoder re-ranking")
    parser.add_argument("--rerank-model", default=None, help="defaults to RERANK_MODEL")
    parser.add_argument("--resume", type=Path, help="continue a run saved in this results file")
    parser.add_argument("--judge-model", default=None, help="defaults to GROQ_MODEL")
    parser.add_argument(
        "--judge-reasoning", default=None, help="judge reasoning effort, e.g. none for qwen3 models"
    )
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions")
    args = parser.parse_args()

    settings = get_settings()
    top_k = args.top_k or settings.top_k
    questions = load_questions(args.split)[: args.limit]
    service = build_service(settings)
    documents = len(service.store.list_documents())
    if not documents:
        raise SystemExit("The index is empty: run eval/build_corpus.py first")

    rerank_model = None if args.no_rerank else (args.rerank_model or settings.rerank_model or None)
    retriever = Retriever(
        service.embedder,
        service.store,
        settings.min_score,
        not args.dense_only,
        CrossEncoderReranker(rerank_model) if rerank_model else None,
        settings.rerank_candidates,
    )
    graph = judge_llm = None
    if not args.retrieval_only:
        llm = build_llm(settings)
        judge_llm = build_llm(
            settings, args.judge_model or settings.groq_model, 600, args.judge_reasoning
        )
        graph = build_graph(retriever, llm, None, args.grade or settings.grade_chunks)

    rows = json.loads(args.resume.read_text(encoding="utf-8"))["rows"] if args.resume else []
    done = {r["id"] for r in rows}
    stopped = None
    for number, question in enumerate(questions, start=1):
        if question["id"] in done:
            continue
        row = {"id": question["id"], "question": question["question"], "answerable": question["answerable"]}
        started = time.perf_counter()
        row |= evaluate_retrieval(question, retriever, top_k)
        row["retrieval_seconds"] = round(time.perf_counter() - started, 2)
        if graph is not None:
            try:
                turn, hits, tokens = run_workflow(graph, question["question"], top_k)
                row["tokens"] = tokens
                row |= evaluate_answer(question, turn, hits, judge_llm)
            except groq.RateLimitError as exc:
                # The provider's message names the account, so keep it out of the results file.
                print(f"Rate limit: {exc.message}", file=sys.stderr)
                stopped = f"stopped by the LLM provider's rate limit at question #{question['id']}"
                break
            time.sleep(args.delay)
        shown = {k: row[k] for k in ("hit", "evidence", "found", "relevance", "grounded") if k in row}
        print(f"[{number}/{len(questions)}] #{question['id']} {shown}", flush=True)
        rows.append(row)

    config = {
        "split": args.split,
        "documents": documents,
        "top_k": top_k,
        "min_score": settings.min_score,
        "grade_chunks": args.grade or settings.grade_chunks,
        "hybrid_search": not args.dense_only,
        "rerank_model": rerank_model,
        "reasoning_effort": settings.llm_reasoning_effort,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "model": settings.groq_model,
        "judge_model": args.judge_model or settings.groq_model,
        "judge_reasoning": args.judge_reasoning or settings.llm_reasoning_effort,
        "embedding_model": settings.embedding_model,
    }
    summary = summarise(rows, args.retrieval_only)
    if stopped:
        summary["incomplete"] = f"{len(rows)}/{len(questions)} questions; {stopped}"
    print("\nConfig: " + json.dumps(config))
    print("\n".join(f"  {key:<24}{value}" for key, value in summary.items()))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    mode = ("retrieval-" if args.retrieval_only else "") + ("dense-" if args.dense_only else "")
    mode += "" if rerank_model else "norerank-"
    path = args.resume or out / f"{args.split}-{mode}{stamp}.json"
    path.write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
