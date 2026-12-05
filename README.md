# Research Intelligence System

Ask questions about your research papers and get answers grounded in them, with citations.

Upload PDFs, text, Markdown or HTML files, or add papers by URL. The system indexes them, finds
the passages relevant to each question, and has an LLM answer **only from those passages**,
citing each claim as `[1]`, `[2]`. Follow-up questions keep the context of the conversation, and
when the documents don't contain the answer, it says so instead of guessing.

## Features

- **Multi-source ingestion**: PDF (with page numbers), TXT, Markdown, HTML and web URLs, with
  duplicate detection and protection against URLs that point into private networks
- **Hybrid retrieval**: semantic vector search (FAISS) combined with keyword search (BM25),
  so both meaning and exact terms such as names, acronyms and numbers are found
- **Grounded answers**: every claim is cited; citations to sources that weren't provided are
  removed, and an answer with no valid citation becomes "Not found in the sources."
- **Conversations with memory**: follow-ups like "how was *it* trained?" are rewritten into
  standalone questions; conversations are saved and survive restarts
- **Web app**: chat with clickable citations, document management and a conversation list
- **REST API** with optional API-key authentication
- **Evaluation suite**: 60 questions over 20 well-known ML papers, measuring retrieval and answer quality

## How it works

```
Ingestion   file / URL -> text extraction -> chunks (~400 tokens) -> embeddings
                       -> FAISS vector index + SQLite (metadata, full-text index)

Question    1. rewrite    turn a follow-up into a standalone question using the conversation
            2. retrieve   vector search + BM25 keyword search, merged by Reciprocal Rank Fusion
            3. generate   the LLM answers from the retrieved passages only, with citations
                          (not found? reword the search and try once more)
            4. save       store the turn in the conversation's history
```

The question pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) workflow;
conversation state is persisted with its SQLite checkpointer.

## Tech stack

| Layer | Technology |
|---|---|
| API and web server | FastAPI, Uvicorn |
| Workflow | LangGraph, LangChain |
| LLM | Groq, `openai/gpt-oss-20b` by default |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (runs locally) |
| Vector search | FAISS |
| Storage and keyword search | SQLite with FTS5 |
| Frontend | A single HTML page, no build step |
| Tests | pytest, Playwright |

## Getting started

You need Python 3.11 or newer and a Groq API key (https://console.groq.com/keys).

**Windows:** double-click `start.bat`. On first run it creates a virtual environment, installs
the dependencies and opens `.env` for you to add your `GROQ_API_KEY`; run it again and the app
opens in your browser. Close the window to stop the server.

**Any platform:**

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # then set GROQ_API_KEY in .env
uvicorn app.main:app
```

Open http://127.0.0.1:8000. The embedding model (~130 MB) downloads on first start.

**Docker:**

```bash
docker build -t research-intel .
docker run -p 8000:8000 --env-file .env -v research-data:/app/data research-intel
```

## Using the web app

1. Open **Documents** (bottom left) and drop in files or paste a URL, such as an arXiv PDF link.
2. Type a question and press Enter. Click a citation such as `1` to see the passage it came from.
3. Ask follow-up questions; "Searched for" shows how a follow-up was interpreted.
4. Previous conversations are listed in the sidebar. Each has its own link (`/#s=<id>`).

If the server sets `API_KEY`, enter it under **Settings**.

## API

Interactive documentation is at http://127.0.0.1:8000/docs.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest` | Add a document: form field `file` (upload) or `url` |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document |
| `POST` | `/query` | Ask a question: `question`, optional `session_id` and `top_k` |
| `GET` | `/sessions` | List conversations, newest first |
| `GET` | `/sessions/{id}` | Conversation history |
| `DELETE` | `/sessions/{id}` | Delete a conversation |
| `GET` | `/health` | Health check |

```bash
curl -F file=@paper.pdf http://127.0.0.1:8000/ingest
curl --form-string url=https://arxiv.org/pdf/1706.03762 http://127.0.0.1:8000/ingest

curl -H "Content-Type: application/json" \
     -d '{"question": "How many attention heads does the Transformer use?", "session_id": "demo"}' \
     http://127.0.0.1:8000/query
```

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

When `API_KEY` is set, send it as the `X-API-Key` header on every request except `/health`.

## Configuration

Settings are read from environment variables or `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | | Required to answer questions |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | LLM; `openai/gpt-oss-120b` is larger |
| `API_KEY` | empty (no auth) | Require this key in the `X-API-Key` header |
| `DATA_DIR` | `data` | Where the index, metadata and conversations are stored |
| `TOP_K` | `8` | Passages retrieved per question |
| `MIN_SCORE` | `0.55` | Minimum similarity for a passage to be used |
| `HYBRID_SEARCH` | `true` | Combine keyword search with vector search |
| `RERANK_MODEL` | empty (off) | Optional cross-encoder re-ranker, e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `GRADE_CHUNKS` | `false` | Have the LLM filter passages before answering (one extra call) |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for reasoning models |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it requires a new `DATA_DIR` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `60` | Chunk length and overlap in tokens |
| `LOG_LEVEL` | `INFO` | |

## Project structure

```
app/
  main.py              FastAPI app, logging, request limits, startup warm-up
  config.py            settings
  api/                 endpoints, dependencies, API-key check
  ingestion/           loaders (PDF, text, HTML, URL), chunking, ingestion service
  retrieval/           embeddings, vector + keyword store, retriever, answer generation
  graph/               LangGraph workflow and state
  memory/              conversation persistence
  static/index.html    web app
eval/                  evaluation questions, corpus builder, evaluation runner, results
scripts/               live smoke test, browser UI test, re-indexing
tests/                 offline unit and API tests
start.bat              one-click launcher for Windows
```

## Evaluation

The evaluation set (`eval/questions.jsonl`) has 60 questions about 20 well-known ML papers
(Transformer, BERT, GPT-3, LoRA, RAG and others), including 5 that the papers can't answer.
Each question has a reference answer, its source paper and the key text that answers it.
Questions are split into a dev set for tuning and a held-out test set.

```bash
python eval/build_corpus.py --background 80       # the 20 papers + 80 other arXiv papers
python eval/run_eval.py --split all --retrieval-only
python eval/run_eval.py --split dev
python eval/run_eval.py --split test
```

Results on a 100-paper corpus (7,614 passages):

| Retrieval (55 answerable questions) | |
|---|---|
| Right paper among the retrieved passages | 96.4% |
| Right passage among the retrieved passages | 72.7% |
| Mean reciprocal rank | 0.882 |

| Answers (dev set, 19 questions, `gpt-oss-20b`) | |
|---|---|
| Relevant answers (scored 4 or 5 out of 5 by an LLM judge) | 78.9% |
| Mean score | 4.47 / 5 |
| Answers supported by their citations | 92.1% |

The answer scores come from a partial run on a small sample, so treat them as indicative.
Full per-question results are in `eval/results/`.

## Testing

```bash
pip install -r requirements-dev.txt
pytest                              # offline: uses a fake embedder and scripted LLM replies
python scripts/smoke_test.py        # end-to-end checks against a running server
python scripts/ui_test.py           # clicks through the web app in Microsoft Edge
```

## Limitations

- Runs as a single server process; the index isn't shared between processes.
- Scanned PDFs need OCR before ingestion.
- Ingestion runs embeddings on the CPU, so adding many papers takes a while.
- Answer speed and volume depend on the LLM provider's rate limits.
