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
  3. grade      LLM keeps only relevant chunks
                none left? reword the search query and retrieve once more
  4. generate   answer from the chunks only, citing [1], [2]...; invalid citations are removed
                and an answer with no valid citation becomes "Not found in the sources."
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
- **Conversations** are listed in the sidebar (remembered by this browser) and stored on the
  server, so they survive restarts. The URL (`/#s=<id>`) links straight to a conversation.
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
| `GET` | `/sessions/{id}` | Conversation history |
| `DELETE` | `/sessions/{id}` | Delete a conversation |
| `GET` | `/health` | Health check (no auth) |

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | | Required for `/query` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` is faster and cheaper |
| `API_KEY` | empty (no auth) | Clients send it as `X-API-Key` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it needs a new `DATA_DIR` |
| `DATA_DIR` | `data` | Index, metadata and conversation databases |
| `TOP_K` | `8` | Chunks retrieved per question |
| `HYBRID_SEARCH` | `true` | Add BM25 keyword search to vector search |
| `LLM_REASONING_EFFORT` | `low` | For reasoning models (gpt-oss, qwen3); `medium`/`high` cost more tokens |
| `MIN_SCORE` | `0.55` | Minimum cosine similarity for a chunk |
| `GRADE_CHUNKS` | `true` | LLM relevance grading (one extra call per question) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `60` | Tokens; applies to newly ingested documents |
| `LOG_LEVEL` | `INFO` | |

## Docker

```bash
docker build -t research-intel .
docker run -p 8000:8000 --env-file .env -v research-data:/app/data research-intel
```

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

Measured 2026-12-05 on a corpus of **100 documents (7,614 chunks)**: the 20 papers the
questions are about plus 80 recent arXiv cs.CL/cs.LG/cs.IR papers as distractors.
LLM-judged scores are estimates from small samples (21-34 questions per split).

**Retrieval** (all 55 answerable questions, no LLM; `evidence recall` = a retrieved chunk
contains the answer's key text, i.e. the right passage, not just the right paper):

| Configuration | Right paper in top-k | MRR | Evidence recall |
|---|---|---|---|
| Vector only, top 5 (initial) | 96.4% | 0.888 | 58.2% |
| Hybrid (vector + BM25), top 5 | 92.7% | 0.876 | 67.3% |
| Vector only, top 8 | 98.2% | 0.890 | 67.3% |
| **Hybrid, top 8 (default)** | **96.4%** | **0.882** | **72.7%** |

Configuration was chosen on the dev split only (dev evidence recall: 61.8% initial, 70.6% hybrid).
Unicode NFKC normalisation was applied before these numbers: it changed 31% of chunks, including the 12.5% that contained PDF ligatures such as `ﬁ`.

**Answers:**

| Metric | Dev, initial config | Test (held out), final config |
|---|---|---|
| Answer model / judge | gpt-oss-120b / gpt-oss-120b | gpt-oss-20b / qwen3.8-27b |
| Retrieval | vector only, top 5 | hybrid, top 8 |
| Answer relevance (judge score >= 4 of 5) | 79.4% | 61.9% (76.2% scoring >= 3) |
| Mean relevance score (1-5) | 4.24 | 3.48 |
| Answered (not "not found") | 91.2% | 81.0% |
| Groundedness (claims supported by cited chunks) | 95.2% | 94.1% |
| Cited the expected paper | 93.5% | 94.1% |
| Unanswerable questions answered "not found" | 100% | 100% |

The two columns are not directly comparable: Groq's free-tier daily token limit (200k per
model) was used up on gpt-oss-120b by the dev run, so the held-out test split ran on the smaller
gpt-oss-20b. **The 87% relevance target is not met yet.** On the test split, of 8 answers below
4: 3 were correct but incomplete, 2 were "not found" although the right passage was retrieved
(the smaller model was over-cautious), 2 were retrieval misses and 1 was wrong (it reported a
384-token context window for GPT-3 instead of 2048). Groundedness stays around 94-95%: when the
system answers, the answer is supported by its citations.

Next steps: re-run `--split test` with gpt-oss-120b once its daily budget resets; add a
cross-encoder re-ranker to raise evidence recall; ask for complete answers in the prompt.

**Live end-to-end test** (`scripts/smoke_test.py` against the running server, real
embeddings and LLM): 17/17 checks passed (ingest file and URL, duplicate detection, rejected
inputs, cited answers, follow-up rewriting, not-found handling, history, document deletion).
After a restart the conversation history was intact, and with `API_KEY` set the API returned 401
without the key and 200 with it. Median `/query` latency 1.3 s; bursts wait for Groq's
per-minute token limit (up to ~25 s observed).

## Test

```bash
pytest                                  # 79 offline tests: fake embedder, scripted LLM replies
python scripts/smoke_test.py            # live end-to-end check against a running server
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
