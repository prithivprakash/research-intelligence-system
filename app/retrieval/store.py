"""Documents and chunks in SQLite, vectors in a FAISS index persisted next to it.

SQLite is the source of truth (it also keeps each vector), so a missing or stale
index file is rebuilt from it. A SQLite FTS5 index over the chunk text, kept in
sync by triggers, provides BM25 keyword search for hybrid retrieval.
Designed for a single server process.
"""

import os
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from app.ingestion.chunking import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_update AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
"""

# Common words that only add noise to keyword search.
STOPWORDS = frozenset(
    "a an and are as at be by can describe did do does for from has have how i in is it its "
    "of on or paper that the their them these this to use used uses using was what when "
    "where which who why with".split()
)
RRF_K = 60  # standard Reciprocal Rank Fusion constant
CANDIDATES = 30  # results taken from each retriever before fusion


def keyword_query(text: str) -> str:
    """FTS5 query that matches any meaningful word; each word quoted so input can't inject syntax."""
    words = dict.fromkeys(
        w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS and len(w) > 1
    )
    return " OR ".join(f'"{w}"' for w in words)

SELECT_DOCUMENTS = """
SELECT d.id, d.name, d.source, d.content_hash, d.created_at, COUNT(c.id) AS chunk_count
FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
"""


@dataclass(frozen=True)
class Document:
    id: int
    name: str
    source: str
    content_hash: str
    created_at: str
    chunk_count: int


@dataclass(frozen=True)
class Hit:
    document_id: int
    document: str
    page: int | None
    text: str
    score: float  # cosine similarity to the query
    rerank_score: float | None = None  # cross-encoder score, when re-ranking is on


class VectorStore:
    def __init__(self, directory: Path, model_name: str, dimension: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._db_path = directory / "metadata.db"
        self._index_path = directory / "index.faiss"
        self._dimension = dimension
        self._lock = threading.RLock()
        with self._db() as db:
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embedding_model', ?)", (model_name,))
            stored = db.execute("SELECT value FROM meta WHERE key = 'embedding_model'").fetchone()[0]
            if not db.execute("SELECT 1 FROM meta WHERE key = 'fts_built'").fetchone():
                # Stores created before keyword search existed: index their chunks once.
                db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
                db.execute("INSERT INTO meta VALUES ('fts_built', '1')")
        if stored != model_name:
            raise RuntimeError(
                f"{directory} was built with {stored!r}, not {model_name!r}. "
                "Use another DATA_DIR or re-ingest."
            )
        self.index = self._load_index()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:  # commits, or rolls back on error
                yield connection
        finally:
            connection.close()

    def _load_index(self) -> faiss.Index:
        with self._db() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM chunks ORDER BY id")]
        if self._index_path.exists():
            try:
                index = faiss.read_index(str(self._index_path))
                if index.d == self._dimension and sorted(faiss.vector_to_array(index.id_map)) == ids:
                    return index
            except RuntimeError:
                pass  # unreadable file: rebuild below
        return self._rebuild_index()

    def _rebuild_index(self) -> faiss.Index:
        # Inner product on normalised vectors is cosine similarity.
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(self._dimension))
        with self._db() as db:
            rows = db.execute("SELECT id, vector FROM chunks ORDER BY id").fetchall()
        if rows:
            vectors = np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
            index.add_with_ids(vectors, np.array([r["id"] for r in rows], dtype=np.int64))
        self._save(index)
        return index

    def _save(self, index: faiss.Index) -> None:
        temporary = self._index_path.with_suffix(".tmp")
        faiss.write_index(index, str(temporary))
        os.replace(temporary, self._index_path)  # never leaves a half-written index

    def find_by_hash(self, content_hash: str) -> Document | None:
        return self._find("d.content_hash = ?", content_hash)

    def find_by_source(self, source: str) -> Document | None:
        """Most recent document ingested from this source (e.g. a URL)."""
        with self._db() as db:
            row = db.execute(
                f"{SELECT_DOCUMENTS} WHERE d.source = ? GROUP BY d.id ORDER BY d.id DESC LIMIT 1",
                (source,),
            ).fetchone()
        return Document(**row) if row else None

    def get(self, document_id: int) -> Document | None:
        return self._find("d.id = ?", document_id)

    def _find(self, condition: str, value: object) -> Document | None:
        with self._db() as db:
            row = db.execute(f"{SELECT_DOCUMENTS} WHERE {condition} GROUP BY d.id", (value,)).fetchone()
        return Document(**row) if row else None

    def list_documents(self) -> list[Document]:
        with self._db() as db:
            rows = db.execute(f"{SELECT_DOCUMENTS} GROUP BY d.id ORDER BY d.id").fetchall()
        return [Document(**row) for row in rows]

    def add(
        self, name: str, source: str, content_hash: str, chunks: list[Chunk], vectors: np.ndarray
    ) -> tuple[Document, bool]:
        """Return (document, created). An existing hash is returned unchanged."""
        if vectors.shape != (len(chunks), self._dimension):
            raise ValueError(f"Unexpected embedding shape {vectors.shape}")
        with self._lock:
            if existing := self.find_by_hash(content_hash):
                return existing, False
            with self._db() as db:
                document_id = db.execute(
                    "INSERT INTO documents (name, source, content_hash, created_at) VALUES (?, ?, ?, ?)",
                    (name, source, content_hash, datetime.now(timezone.utc).isoformat()),
                ).lastrowid
                ids = [
                    db.execute(
                        "INSERT INTO chunks (document_id, page, text, vector) VALUES (?, ?, ?, ?)",
                        (document_id, chunk.page, chunk.text, vector.tobytes()),
                    ).lastrowid
                    for chunk, vector in zip(chunks, vectors)
                ]
            self.index.add_with_ids(vectors, np.array(ids, dtype=np.int64))
            self._save(self.index)
            return self.get(document_id), True

    def search(self, query: np.ndarray, top_k: int, text: str | None = None) -> list[Hit]:
        """Best matches first. `query` has shape (1, dimension).

        With `text`, dense and BM25 keyword results are merged by Reciprocal Rank Fusion,
        so exact terms (names, acronyms, numbers) are found even when the embedding
        misses them. `Hit.score` is always the cosine similarity to the query.
        """
        with self._lock:  # FAISS must not be searched while it is being modified
            if not self.index.ntotal:
                return []
            depth = min(max(top_k, CANDIDATES) if text else top_k, self.index.ntotal)
            scores, ids = self.index.search(query, depth)
            dense = [int(i) for i in ids[0] if i >= 0]
            cosine = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}
            if text:
                fused: dict[int, float] = {}
                for ranking in (dense, self._keyword_ids(text, CANDIDATES)):
                    for rank, chunk_id in enumerate(ranking, start=1):
                        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
                chosen = sorted(fused, key=fused.get, reverse=True)[:top_k]
            else:
                chosen = dense[:top_k]
            if not chosen:
                return []
            with self._db() as db:
                rows = db.execute(
                    "SELECT c.id, c.document_id, d.name, c.page, c.text, c.vector FROM chunks c "
                    "JOIN documents d ON d.id = c.document_id "
                    f"WHERE c.id IN ({','.join('?' * len(chosen))})",
                    chosen,
                ).fetchall()
        by_id = {row["id"]: row for row in rows}
        hits = []
        for chunk_id in chosen:
            if r := by_id.get(chunk_id):
                score = cosine.get(chunk_id)
                if score is None:  # found only by keyword search
                    score = float(np.frombuffer(r["vector"], dtype=np.float32) @ query[0])
                hits.append(Hit(r["document_id"], r["name"], r["page"], r["text"], score))
        return hits

    def _keyword_ids(self, text: str, limit: int) -> list[int]:
        match = keyword_query(text)
        if not match:
            return []
        with self._db() as db:
            rows = db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def chunk_texts(self) -> list[tuple[int, str]]:
        with self._db() as db:
            return [(r[0], r[1]) for r in db.execute("SELECT id, text FROM chunks ORDER BY id")]

    def update_chunks(self, ids: list[int], texts: list[str], vectors: np.ndarray) -> None:
        """Replace chunk text and vectors in place (used for re-indexing)."""
        if vectors.shape != (len(ids), self._dimension):
            raise ValueError(f"Unexpected embedding shape {vectors.shape}")
        with self._lock:
            with self._db() as db:
                db.executemany(
                    "UPDATE chunks SET text = ?, vector = ? WHERE id = ?",
                    [(t, v.tobytes(), i) for i, t, v in zip(ids, texts, vectors)],
                )
            self.index = self._rebuild_index()

    def delete(self, document_id: int) -> bool:
        with self._lock:
            with self._db() as db:
                ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))]
                deleted = db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount
            if ids:
                self.index.remove_ids(np.array(ids, dtype=np.int64))
                self._save(self.index)
            return bool(deleted)
