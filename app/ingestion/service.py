import hashlib

from app.ingestion.chunking import chunk_pages
from app.ingestion.errors import IngestionError
from app.ingestion.loaders import Page
from app.retrieval.embeddings import Embedder
from app.retrieval.store import Document, VectorStore


class IngestionService:
    def __init__(self, embedder: Embedder, store: VectorStore, chunk_size: int, chunk_overlap: int):
        self.embedder = embedder
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(self, name: str, source: str, pages: list[Page]) -> tuple[Document, bool]:
        """Return (document, created). Documents with identical text are stored once."""
        content_hash = hashlib.sha256("\f".join(p.text for p in pages).encode()).hexdigest()
        if existing := self.store.find_by_hash(content_hash):
            return existing, False  # skip the cost of embedding again
        chunks = chunk_pages(pages, self.embedder.count_tokens, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise IngestionError("No extractable text")
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        return self.store.add(name, source, content_hash, chunks, vectors)
