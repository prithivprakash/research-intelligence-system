"""Retrieval pipeline: hybrid search (vectors + BM25), then optional cross-encoder re-ranking."""

from dataclasses import dataclass, replace
from functools import cached_property

from app.retrieval.embeddings import Embedder
from app.retrieval.store import Hit, VectorStore


class CrossEncoderReranker:
    """Scores each (question, passage) pair jointly, which ranks far better than comparing
    two separately computed embeddings. Runs locally; the model loads on first use."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @cached_property
    def _model(self):
        from sentence_transformers import CrossEncoder  # slow import

        return CrossEncoder(self.model_name, max_length=512)

    def scores(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(question, t) for t in texts], batch_size=16)]


@dataclass
class Retriever:
    embedder: Embedder
    store: VectorStore
    min_score: float = 0.55  # cosine similarity
    hybrid: bool = True
    reranker: CrossEncoderReranker | None = None
    candidates: int = 30  # chunks re-ranked per question

    def retrieve(self, question: str, top_k: int) -> list[Hit]:
        depth = max(top_k, self.candidates) if self.reranker else top_k
        query = self.embedder.embed_query(question)
        hits = self.store.search(query, depth, question if self.hybrid else None)
        hits = [h for h in hits if h.score >= self.min_score]
        if self.reranker and hits:
            scores = self.reranker.scores(question, [h.text for h in hits])
            ranked = sorted(zip(scores, range(len(hits))), reverse=True)
            hits = [replace(hits[i], rerank_score=round(s, 3)) for s, i in ranked]
        return hits[:top_k]
