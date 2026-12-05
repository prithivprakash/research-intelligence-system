# Research Intelligence System

Multi-source RAG over research documents, built with LangChain, LangGraph, FAISS and FastAPI.

**Status:** All six phases are implemented and tested, plus a web frontend at `/`. Measured results are in `README.md`; the 87% relevance target is not met yet (see there).

## Goals

| Goal | Target |
|---|---|
| Corpus | 200+ research documents |
| Retrieval | Semantic search with context-aware retrieval |
| Answer relevance | 87% or higher on an internal evaluation set (measured: 78.9% on 19 dev questions with gpt-oss-20b; held-out test pending; see README) |
| Conversation | Multi-turn, with persistent memory |
| Answers | Grounded in sources, with citations |
| Interface | FastAPI endpoints for real-time ingestion and querying |

## Architecture

```
Ingestion:  sources -> loaders -> chunker -> embeddings -> FAISS index + metadata store

Query:      question -> LangGraph workflow
              1. rewrite the question using chat history
              2. retrieve top-k chunks from FAISS
              3. grade chunks for relevance (retry retrieval once if none pass)
              4. generate an answer with citations
              5. save the turn to memory
```

## Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| API | FastAPI, Uvicorn | |
| Orchestration | LangGraph, LangChain | |
| Vector store | FAISS (`faiss-cpu`) | Persisted to disk |
| Embeddings | `sentence-transformers` with `BAAI/bge-small-en-v1.5` | Runs locally; no API key |
| LLM | Groq (`openai/gpt-oss-20b`, the cheapest) via `langchain-groq` | `openai/gpt-oss-120b` as a larger option |
| Memory and metadata | SQLite | LangGraph SQLite checkpointer |
| Tests | pytest | |

## Project layout

```
research-intelligence-system/
├── app/
│   ├── main.py            # FastAPI app
│   ├── config.py          # settings from environment variables
│   ├── api/               # route handlers
│   ├── ingestion/         # loaders, chunking, indexing
│   ├── retrieval/         # embeddings, FAISS store, retriever
│   ├── graph/             # LangGraph state, nodes, workflow
│   └── memory/            # conversation persistence
├── eval/
│   ├── questions.jsonl    # evaluation set
│   └── run_eval.py
├── tests/
├── data/                  # documents and index (git-ignored)
├── .env.example
├── requirements.txt
└── README.md
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest` | Upload a file or submit a URL for indexing |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/query` | Ask a question; takes `question` and `session_id` |
| `GET` | `/sessions/{id}` | Get conversation history |
| `DELETE` | `/sessions/{id}` | Delete a conversation |
| `GET` | `/health` | Health check |

Example `/query` response:

```json
{
  "answer": "... [1]",
  "sources": [{"id": 1, "document": "paper.pdf", "page": 4, "snippet": "..."}],
  "session_id": "abc123"
}
```

## Build plan

### Phase 1: Foundation
- [x] Project skeleton, config, `requirements.txt`, `.gitignore`, `.env.example`
- [x] `/health` endpoint and first test

### Phase 2: Ingestion
- [x] Loaders for PDF, text, Markdown and web pages
- [x] Chunking (start at about 400 tokens with 60 overlap, within the embedding model's 512-token limit, then tune)
- [x] Embeddings and FAISS index with save and load
- [x] Skip duplicate documents using a content hash
- [x] `/ingest` and `/documents` endpoints

### Phase 3: Retrieval and answering
- [x] Top-k semantic search
- [x] Answer generation with citations
- [x] Say "not found in the sources" when retrieval is weak
- [x] `/query` endpoint

### Phase 4: Conversation workflow
- [x] LangGraph state and nodes
- [x] Question rewriting and relevance grading
- [x] Persistent memory per session
- [x] `/sessions/{id}` endpoint

### Phase 5: Evaluation
- [x] Write 50 or more questions with expected answers and sources
- [x] Measure retrieval hit rate, answer relevance and groundedness
- [x] Tune chunk size, top-k and prompts; keep some questions held out
- [x] Record the measured results in `README.md`

### Phase 6: Hardening
- [x] Error handling, logging, input size limits
- [x] API key authentication
- [x] Dockerfile and setup instructions

## Configuration

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | LLM access; keep in `.env`, never commit |
| `GROQ_MODEL` | Groq model ID |
| `EMBEDDING_MODEL` | `sentence-transformers` model name |
| `DATA_DIR` | Location of documents, index and database |
| `TOP_K` | Number of chunks to retrieve |

## Done when

- [ ] 200+ documents ingest without errors (100 ingested; stopped early by choice, 1 PDF over the size limit skipped)
- [x] Every answer cites its sources or says none were found
- [x] Conversations survive a server restart
- [x] The evaluation script reports a reproducible relevance score
- [ ] Answer relevance of 87% or higher (78.9% on 19 dev questions with gpt-oss-20b; held-out test pending)
