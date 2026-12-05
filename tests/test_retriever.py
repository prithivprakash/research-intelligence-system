from app.ingestion.chunking import Chunk
from app.retrieval.retriever import Retriever
from app.retrieval.store import VectorStore
from tests.conftest import FakeEmbedder

TEXTS = ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"]


class ReverseAlphabetReranker:
    """Deterministic stand-in: ranks passages by reverse alphabetical order."""

    def scores(self, question, texts):
        order = sorted(texts, reverse=True)
        return [float(len(texts) - order.index(t)) for t in texts]


def make(tmp_path, **kwargs) -> Retriever:
    embedder = FakeEmbedder()
    store = VectorStore(tmp_path, "fake", embedder.dimension)
    for n, text in enumerate(TEXTS):
        store.add(f"d{n}", f"d{n}", f"h{n}", [Chunk(text, None)], embedder.embed([text]))
    return Retriever(embedder, store, min_score=-1.0, **kwargs)


def test_reranker_reorders_and_scores(tmp_path):
    retriever = make(tmp_path, reranker=ReverseAlphabetReranker(), candidates=10)

    hits = retriever.retrieve("anything", 2)

    assert [h.text for h in hits] == ["gamma delta", "eta theta"]
    assert hits[0].rerank_score > hits[1].rerank_score


def test_reranker_sees_more_candidates_than_returned(tmp_path):
    seen = []

    class Recording(ReverseAlphabetReranker):
        def scores(self, question, texts):
            seen.append(len(texts))
            return super().scores(question, texts)

    make(tmp_path, reranker=Recording(), candidates=4).retrieve("q", 1)

    assert seen == [4]


def test_min_score_filters_before_returning(tmp_path):
    retriever = make(tmp_path)
    retriever.min_score = 1.01  # above any cosine similarity

    assert retriever.retrieve("alpha", 3) == []
