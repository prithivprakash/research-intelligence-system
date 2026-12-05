import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.ingestion.chunking import chunk_pages
from app.ingestion.loaders import Page

TEXT = " ".join(f"word{i}" for i in range(200))


def upload(client, name="notes.txt", data=TEXT.encode()):
    return client.post("/ingest", files={"file": (name, data)})


def test_ingest_and_list(client):
    response = upload(client)

    assert response.status_code == 201
    assert response.json()["chunk_count"] > 1
    assert response.json()["duplicate"] is False
    assert [d["name"] for d in client.get("/documents").json()] == ["notes.txt"]


def test_duplicate_content_is_stored_once(client):
    first = upload(client).json()
    second = upload(client, name="copy.md")

    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first["id"]
    assert len(client.get("/documents").json()) == 1


def test_delete_removes_vectors(client):
    keep = upload(client).json()
    drop = upload(client, "other.txt", b"something else entirely").json()

    assert client.delete(f"/documents/{drop['id']}").status_code == 204
    assert client.delete(f"/documents/{drop['id']}").status_code == 404
    assert client.app.state.service.store.index.ntotal == keep["chunk_count"]


@pytest.mark.parametrize("damage", [None, "delete", "corrupt"])
def test_index_survives_restart(client, make_app, settings, damage):
    chunks = upload(client).json()["chunk_count"]
    path = settings.data_dir / "index.faiss"
    if damage == "delete":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"garbage")

    restarted = TestClient(make_app())

    assert len(restarted.get("/documents").json()) == 1
    assert restarted.app.state.service.store.index.ntotal == chunks


def blank_pdf() -> bytes:
    writer, buffer = PdfWriter(), io.BytesIO()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "name, data, status",
    [
        ("image.png", b"x", 415),
        ("empty.txt", b"   ", 422),
        ("broken.pdf", b"not a pdf", 422),
        ("scanned.pdf", blank_pdf(), 422),
        ("binary.txt", b"\xff\xfe\x00", 422),
        ("big.txt", b"a" * 5001, 413),
    ],
)
def test_rejected_files(client, name, data, status):
    assert upload(client, name, data).status_code == status
    assert client.get("/documents").json() == []


def test_needs_exactly_one_input(client):
    assert client.post("/ingest").status_code == 400
    both = client.post("/ingest", files={"file": ("a.txt", b"a")}, data={"url": "https://example.com"})
    assert both.status_code == 400


def test_chunks_keep_page_numbers_and_size():
    pages = [Page(TEXT, 1), Page("short page", 2)]

    chunks = chunk_pages(pages, lambda t: len(t.split()), size=50, overlap=10)

    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text.split()) <= 50 for c in chunks)


def test_same_url_is_not_fetched_again(client, monkeypatch):
    calls = []

    def fake_load_url(url, max_bytes):
        calls.append(url)
        return [Page(f"content of {url} " * 5)]

    monkeypatch.setattr("app.api.documents.load_url", fake_load_url)

    first = client.post("/ingest", data={"url": "https://example.org/paper.pdf"})
    again = client.post("/ingest", data={"url": "https://example.org/paper.pdf"})

    assert first.status_code == 201
    assert again.status_code == 200 and again.json()["duplicate"] is True
    assert again.json()["id"] == first.json()["id"]
    assert calls == ["https://example.org/paper.pdf"]  # fetched once
