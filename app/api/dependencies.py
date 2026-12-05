import threading

from fastapi import Depends, HTTPException, Request
from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import Settings, get_settings
from app.graph.workflow import build_graph
from app.ingestion.service import IngestionService
from app.memory.sessions import open_checkpointer
from app.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from app.retrieval.retriever import CrossEncoderReranker, Retriever
from app.retrieval.store import VectorStore

_build_lock = threading.RLock()


def get_embedder(request: Request, settings: Settings = Depends(get_settings)) -> Embedder:
    state = request.app.state
    with _build_lock:
        if getattr(state, "embedder", None) is None:
            state.embedder = SentenceTransformerEmbedder(settings.embedding_model)
    return state.embedder


def get_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
) -> IngestionService:
    """One service per app, built on first use so startup and /health stay fast."""
    state = request.app.state
    with _build_lock:
        if getattr(state, "service", None) is None:
            store = VectorStore(settings.data_dir, settings.embedding_model, embedder.dimension)
            state.service = IngestionService(
                embedder, store, settings.chunk_size, settings.chunk_overlap
            )
    return state.service


REASONING_MODELS = ("gpt-oss", "qwen3")


def make_llm(
    settings: Settings,
    model: str | None = None,
    max_retries: int = 2,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
) -> ChatGroq:
    model = model or settings.groq_model
    effort = reasoning_effort or settings.llm_reasoning_effort
    extra = {}
    if effort and any(m in model for m in REASONING_MODELS):
        extra["reasoning_effort"] = effort
    return ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=max_tokens,
        timeout=60,
        max_retries=max_retries,
        **extra,
    )


def get_llm(request: Request, settings: Settings = Depends(get_settings)) -> BaseChatModel:
    if not settings.groq_api_key.get_secret_value():
        raise HTTPException(503, "GROQ_API_KEY is not set")
    state = request.app.state
    with _build_lock:
        if getattr(state, "llm", None) is None:
            state.llm = make_llm(settings, max_retries=2)
    return state.llm


def get_reranker(request: Request, settings: Settings = Depends(get_settings)):
    """None when re-ranking is off. Tests override this to stay offline."""
    if not settings.rerank_model:
        return None
    state = request.app.state
    with _build_lock:
        if getattr(state, "reranker", None) is None:
            state.reranker = CrossEncoderReranker(settings.rerank_model)
    return state.reranker


def get_checkpointer(request: Request, settings: Settings = Depends(get_settings)) -> SqliteSaver:
    state = request.app.state
    with _build_lock:
        if getattr(state, "checkpointer", None) is None:
            state.checkpointer = open_checkpointer(settings.data_dir)
    return state.checkpointer


def get_graph(
    request: Request,
    settings: Settings = Depends(get_settings),
    service: IngestionService = Depends(get_service),
    llm: BaseChatModel = Depends(get_llm),
    checkpointer: SqliteSaver = Depends(get_checkpointer),
    reranker=Depends(get_reranker),
):
    state = request.app.state
    with _build_lock:
        if getattr(state, "graph", None) is None:
            retriever = Retriever(
                service.embedder,
                service.store,
                settings.min_score,
                settings.hybrid_search,
                reranker,
                settings.rerank_candidates,
            )
            state.graph = build_graph(retriever, llm, checkpointer, settings.grade_chunks)
    return state.graph
