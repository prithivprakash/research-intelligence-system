import sqlite3

import numpy as np

from app.ingestion.chunking import Chunk
from app.retrieval.store import VectorStore, keyword_query
from tests.conftest import FakeEmbedder

TEXTS = [
    "Residual networks ease the training of very deep models.",
    "The Transformer adds sinusoidal positional encodings to the input embeddings.",
    "Adam uses default settings alpha 0.001, beta1 0.9 and beta2 0.999.",
]


def make_store(path) -> tuple[VectorStore, FakeEmbedder]:
    embedder = FakeEmbedder()
    store = VectorStore(path, "fake", embedder.dimension)
    for n, text in enumerate(TEXTS):
        store.add(f"doc{n}.txt", f"doc{n}.txt", f"hash{n}", [Chunk(text, None)], embedder.embed([text]))
    return store, embedder


def test_keyword_query_drops_stopwords_and_quotes_words():
    assert keyword_query('What are Adam\'s "default" hyperparameters? OR NEAR(') == (
        '"adam" OR "default" OR "hyperparameters" OR "near"'
    )
    assert keyword_query("what is it?") == ""


def test_hybrid_search_finds_exact_terms(tmp_path):
    store, embedder = make_store(tmp_path)
    question = "How are positional encodings added?"

    # The fake embedder is random, so only the keyword side can find the right chunk.
    hits = store.search(embedder.embed_query(question), 1, question)

    assert hits[0].document == "doc1.txt"
    expected = float(embedder.embed([TEXTS[1]])[0] @ embedder.embed_query(question)[0])
    assert abs(hits[0].score - expected) < 1e-5  # score is cosine, also for keyword-only hits


def test_stemming_matches_word_forms(tmp_path):
    store, embedder = make_store(tmp_path)

    hits = store.search(embedder.embed_query("q"), 1, "residual network training")

    assert hits[0].document == "doc0.txt"


def test_deleted_documents_leave_the_keyword_index(tmp_path):
    store, embedder = make_store(tmp_path)
    store.delete(3)  # ids start at 1: doc2.txt

    hits = store.search(embedder.embed_query("q"), 3, "adam default settings")

    assert "doc2.txt" not in [h.document for h in hits]


def test_existing_store_gets_keyword_index(tmp_path):
    store, embedder = make_store(tmp_path)
    with sqlite3.connect(tmp_path / "metadata.db") as db:  # simulate a store from before FTS
        db.execute("DELETE FROM meta WHERE key = 'fts_built'")
        db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")

    reopened = VectorStore(tmp_path, "fake", embedder.dimension)

    hits = reopened.search(embedder.embed_query("q"), 1, "sinusoidal positional")
    assert hits[0].document == "doc1.txt"


def test_dense_only_search_ignores_keywords(tmp_path):
    store, embedder = make_store(tmp_path)
    query = embedder.embed([TEXTS[0]])

    assert store.search(query, 1)[0].document == "doc0.txt"
    assert len(store.search(np.zeros((1, embedder.dimension), dtype=np.float32), 5)) == 3


def test_update_chunks_refreshes_text_vectors_and_keywords(tmp_path):
    store, embedder = make_store(tmp_path)
    new_text = "Batch normalization reduces internal covariate shift."

    store.update_chunks([1], [new_text], embedder.embed([new_text]))

    assert dict(store.chunk_texts())[1] == new_text
    assert store.search(embedder.embed([new_text]), 1)[0].text == new_text
    assert store.search(embedder.embed_query("q"), 1, "covariate shift")[0].text == new_text
    assert TEXTS[0] not in [h.text for h in store.search(embedder.embed_query("q"), 3, "residual")]


def test_ligatures_are_normalised():
    from app.ingestion.loaders import load_text

    assert load_text("ﬁxed-length classiﬁcation".encode())[0].text == "fixed-length classification"
