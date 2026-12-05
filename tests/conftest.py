import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_embedder, get_reranker
from app.config import Settings, get_settings
from app.main import create_app


class FakeEmbedder:
    """Deterministic and offline: one token per word."""

    dimension = 8

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = [np.frombuffer(hashlib.sha256(t.encode()).digest()[:8], dtype=np.uint8) for t in texts]
        vectors = np.array(rows, dtype=np.float32) + 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None, data_dir=tmp_path, chunk_size=50, chunk_overlap=10, max_upload_bytes=5000
    )


@pytest.fixture
def make_app(settings):
    def build():
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_embedder] = FakeEmbedder
        app.dependency_overrides[get_reranker] = lambda: None
        return app

    return build


@pytest.fixture
def client(make_app) -> TestClient:
    return TestClient(make_app())
