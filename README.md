# Research Intelligence System

Multi-source RAG over research documents: ingest PDFs, text, Markdown, HTML and web pages,
then ask questions in multi-turn conversations and get answers with citations.
Built with FastAPI, LangGraph, FAISS, local `bge-small` embeddings and Groq LLMs.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the design.

**Status:** all six phases are built and tested, plus a web frontend. Evaluation results are [below](#evaluation-results).

## How a question is answered

```
POST /query {question, session_id}
  1. rewrite    follow-up -> standalone question, using the session's last turns
  2. retrieve   hybrid search: FAISS vectors + SQLite FTS5 (BM25) keywords,
                merged with Reciprocal Rank Fusion; top-k chunks with cosine >= MIN_SCORE
                (optional: cross-encoder re-ranking, RERANK_MODEL)
  3. grade      optional (GRADE_CHUNKS): LLM drops irrelevant chunks
  4. generate   answer from the chunks only, citing [1], [2]...; invalid citations are removed
                and an answer with no valid citation becomes "Not found in the sources."
                not found? reword the search query, retrieve and answer once more
  5. save       turn stored in data/memory.db (survives restarts)
```

## Setup

Requires Python 3.11+ and a free Groq API key from https://console.groq.com/keys.

Windows (PowerShell):

```powershell
py -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env      # then edit .env: set GROQ_API_KEY (and API_KEY if not on localhost)
```

macOS / Linux:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
cp -n .env.example .env     # then edit .env
```

The embedding model (~130 MB) downloads on first use.

## Run

**Windows, easiest:** double-click `start.bat`. It sets things up on first use, starts the
server and opens the web app in your browser. Close its window to stop.

Or from a terminal:

```bash
uvicorn app.main:app --reload
```

- **Web app: http://127.0.0.1:8000/** (chat, citations, document upload)
- Interactive API docs: http://127.0.0.1:8000/docs (click **Authorize** if you set `API_KEY`)
- Health check: http://127.0.0.1:8000/health

Run a single server process: the index and databases in `DATA_DIR` are not shared between processes.

## Use the web app

Open http://127.0.0.1:8000/ in a browser.

- **Documents** (bottom left): drag in PDFs, TXT, Markdown or HTML files, or paste a URL
  (e.g. an arXiv PDF link). The table lists everything indexed; the bin icon deletes a document.
- **Chat**: ask a question and press Enter (Shift+Enter for a new line). Click a citation
  chip like `1` to open the passage it came from. Follow-up questions use the conversation,
  and "Searched for" shows how a follow-up was rewritten.
- **Conversations** are stored on the server (they survive restarts) and listed in the sidebar
  in every browser. The URL (`/#s=<id>`) links straight to a conversation.
- **Settings**: enter the API key if the server sets `API_KEY`. The dot in the top right shows
  whether the server is up and has a Groq key.

## Use the API

If `API_KEY` is set, add `-H "X-API-Key: <your key>"` to every request except `/health`.

```bash
# Ingest a file or a URL (PDF, TXT, MD, HTML; scanned PDFs need OCR first)
curl -F file=@paper.pdf http://127.0.0.1:8000/ingest
curl --form-string url=https://arxiv.org/pdf/1706.03762 http://127.0.0.1:8000/ingest

# List and delete documents
curl http://127.0.0.1:8000/documents
curl -X DELETE http://127.0.0.1:8000/documents/1

# Ask a question (omit session_id to start a new session; the response returns one)
curl -H "Content-Type: application/json" \
     -d '{"question": "How many attention heads does the Transformer use?", "session_id": "demo"}' \
     http://127.0.0.1:8000/query

# Follow-up in the same session: "it" is resolved from the history
curl -H "Content-Type: application/json" \
     -d '{"question": "And how was it trained?", "session_id": "demo"}' \
     http://127.0.0.1:8000/query

# Conversation history, and deleting it
curl http://127.0.0.1:8000/sessions/demo
curl -X DELETE http://127.0.0.1:8000/sessions/demo
```

PowerShell equivalent for a query:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType application/json `
  -Body '{"question": "What is LoRA?", "session_id": "demo"}'
```

Example response:

```json
{
  "answer": "The base Transformer uses 8 parallel attention heads [1].",
  "found": true,
  "sources": [{"id": 1, "document_id": 1, "document": "https://arxiv.org/pdf/1706.03762",
               "page": 5, "snippet": "...", "score": 0.81}],
  "session_id": "demo",
  "search_query": "How many attention heads does the Transformer use?"
}
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest` | Upload a file (`file`) or submit a URL (`url`) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/query` | `question`, optional `session_id` and `top_k` |
| `GET` | `/sessions` | List conversations, newest first |
| `GET` | `/sessions/{id}` | Conversation history |
| `DELETE` | `/sessions/{id}` | Delete a conversation |
| `GET` | `/health` | Health check (no auth) |

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | | Required for `/query` |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Cheapest Groq model; `openai/gpt-oss-120b` is larger and costs about twice as much |
| `API_KEY` | empty (no auth) | Clients send it as `X-API-Key` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it needs a new `DATA_DIR` |
| `DATA_DIR` | `data` | Index, metadata and conversation databases |
| `TOP_K` | `8` | Chunks retrieved per question |
| `HYBRID_SEARCH` | `true` | Add BM25 keyword search to vector search |
| `RERANK_MODEL` | empty (off) | Optional cross-encoder re-ranker, e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `LLM_REASONING_EFFORT` | `low` | For reasoning models (gpt-oss, qwen3); `medium`/`high` cost more tokens |
| `MIN_SCORE` | `0.55` | Minimum cosine similarity for a chunk |
| `GRADE_CHUNKS` | `false` | LLM relevance grading before answering (one extra call per question) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `60` | Tokens; applies to newly ingested documents |
| `LOG_LEVEL` | `INFO` | |

## Docker

```bash
docker build -t research-intel .
docker run -p 8000:8000 --env-file .env -v research-data:/app/data research-intel
```

The image has not been built and tested yet (the development machine lacked the memory for
Docker Desktop). Check it with `docker build` and `python scripts/smoke_test.py` before relying on it.

## Evaluation

`eval/questions.jsonl` has 60 questions about 20 well-known ML papers (55 answerable,
5 deliberately unanswerable), split into `dev` (for tuning) and a held-out `test` split.

```bash
# Stop the API server first (single-process store), then:
python eval/build_corpus.py --background 80      # 20 core papers + 80 recent arXiv papers
python eval/run_eval.py --split all --retrieval-only   # fast, no LLM calls
python eval/run_eval.py --split dev               # tune on this
python eval/run_eval.py --split test              # report this
```

Results are saved as JSON in `eval/results/`. Answer relevance and groundedness are judged
by an LLM (by default the same model), so treat them as estimates.

### Evaluation results

Measured 2026-12-04/05 on **100 documents (7,614 chunks)**: the 20 papers the questions are
about plus 80 recent arXiv cs.CL/cs.LG/cs.IR papers as distractors. Settings were chosen on the
dev split only; the test split is held out. LLM-judged scores are estimates from small samples.

**Retrieval** (no LLM; *evidence recall* = a retrieved chunk contains the answer's key text,
i.e. the right passage, not just the right paper):

| Configuration (all 55 answerable questions) | Right paper in top-k | MRR | Evidence recall |
|---|---|---|---|
| Vector only, top 5 (initial) | 96.4% | 0.888 | 58.2% |
| Hybrid (vector + BM25), top 5 | 92.7% | 0.876 | 67.3% |
| Vector only, top 8 | 98.2% | 0.890 | 67.3% |
| **Hybrid, top 8 (default)** | **96.4%** | **0.882** | **72.7%** |

| Re-ranking experiment (dev split, top 8) | Evidence recall | Retrieval time |
|---|---|---|
| Hybrid, no re-ranker (default) | 70.6% | 0.05 s |
| + cross-encoder MiniLM-L6 | 73.5% | 1.9 s |
| + cross-encoder MiniLM-L12 (top 5) | 64.7% | 5.3 s |

The re-ranker found the right passage for 1 more question in 34 at ~2 s per question on CPU, so
it is off by default (`RERANK_MODEL`). Unicode NFKC normalisation was applied before these
numbers: it changed 31% of chunks, including the 12.5% that contained PDF ligatures such as `ﬁ`.

**Answers** (gpt-oss-20b answering, the default and cheapest model):

| Dev split, same model and judge | Before fix (25 q)* | **Current pipeline (19 of 37 q)** |
|---|---|---|
| Answer relevance (judge score >= 4 of 5) | 68.0% | **78.9%** |
| Mean relevance score (1-5) | 3.80 | **4.47** |
| Answered (not "not found") | 84.0% | **100%** |
| Groundedness (claims supported by cited chunks) | 90.5% | **92.1%** |
| LLM tokens per question | ~3,200 | ~3,600 |

\* Partial run whose results file was not kept; numbers from its log. Its judge used reasoning,
the current run's judge does not.

The fix: the LLM chunk grader saw only the first 700 characters of each ~1,700-character chunk,
so it rejected chunks whose answer came later (e.g. "340M parameters" at character 1,482) and the
system replied "not found". Grading is now off by default (`GRADE_CHUNKS`), sees whole chunks
when on, and a "not found" answer triggers one retry with a reworded search.
The judge was qwen/qwen3.8-27b (a separate Groq quota); the run stopped at 19/37 questions when
gpt-oss-20b's free daily budget (200k tokens) ran out.

Earlier measurements, before the fix:

| Run | Answer relevance | Groundedness | Not-found accuracy |
|---|---|---|---|
| Dev, gpt-oss-120b, vector top 5, 120b judge (37 q) | 79.4% | 95.2% | 100% |
| Test (held out), gpt-oss-20b, hybrid top 8 with 700-char grader (23 q) | 61.9% | 94.1% | 100% |

**Not finished:** the held-out test split with the current pipeline, and the last 18 dev
questions. They need about 150k gpt-oss-20b tokens (under $0.02 on Groq's paid tier, or a day's
free budget). To finish:

```bash
python eval/run_eval.py --split dev --judge-model qwen/qwen3.8-27b --judge-reasoning none     --resume eval/results/dev-norerank-20261205-074014.json
python eval/run_eval.py --split test --judge-model qwen/qwen3.8-27b --judge-reasoning none
```

The 87% relevance target from the plan is not reached yet (78.9% on the partial dev run).

**Live tests** against the running server with real embeddings and LLM:
`scripts/smoke_test.py` 17/17 checks (ingest file and URL, duplicates, rejected inputs, cited
answers, follow-ups, not-found, history, deletion); `scripts/ui_test.py` 19/19 checks clicking
through the web app in Microsoft Edge (upload, answer, citation, follow-up, reload, sidebar,
deletes, phone layout); conversation history intact after a restart; with `API_KEY` set the API
returned 401 without the key and 200 with it; `start.bat` starts the app. Unthrottled `/query`
latency is about 1-1.3 s; bursts wait for Groq's per-minute token limit.

## Test

```bash
pytest                                  # offline tests: fake embedder, scripted LLM replies
python scripts/smoke_test.py            # live end-to-end check against a running server
python scripts/ui_test.py               # clicks through the web app in Edge (pip install playwright)
python scripts/smoke_test.py --check-session smoke-1   # after a restart: history kept?
```

## Maintenance

```bash
python scripts/reindex.py   # normalise stored text (PDF ligatures) and re-embed; stop the server first
```

## Groq free-tier limits

The free tier allows about 8,000 tokens per minute and 200,000 tokens per day per model
(`gpt-oss-120b` and `gpt-oss-20b` have separate budgets). One question uses roughly
3,000-5,000 tokens, so a burst of questions can wait a few seconds for the per-minute limit
(the client retries automatically), and the full evaluation needs more than a day's budget.
Set `GROQ_MODEL=openai/gpt-oss-20b` to use the second budget, or upgrade the Groq plan.
