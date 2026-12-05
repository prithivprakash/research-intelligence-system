"""Build the app's components in-process for scripts (no server needed).

Stop the API server before running a script that writes to the same DATA_DIR:
the store is designed for a single process.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_groq import ChatGroq  # noqa: E402

from app.api.dependencies import make_llm  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402
from app.retrieval.embeddings import SentenceTransformerEmbedder  # noqa: E402
from app.retrieval.store import VectorStore  # noqa: E402


def build_service(settings: Settings | None = None) -> IngestionService:
    settings = settings or get_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = VectorStore(settings.data_dir, settings.embedding_model, embedder.dimension)
    return IngestionService(embedder, store, settings.chunk_size, settings.chunk_overlap)


def build_llm(
    settings: Settings | None = None,
    model: str | None = None,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
) -> ChatGroq:
    settings = settings or get_settings()
    if not settings.groq_api_key.get_secret_value():
        sys.exit("GROQ_API_KEY is not set in .env")
    return make_llm(settings, model, 6, max_tokens, reasoning_effort)  # the SDK backs off on rate limits
