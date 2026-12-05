import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app


def make_client(**overrides) -> TestClient:
    app = create_app()
    # _env_file=None keeps the developer's real .env out of the tests.
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **overrides)
    return TestClient(app)


@pytest.mark.parametrize("key, configured", [("", False), ("test-key", True)])
def test_health(key, configured):
    response = make_client(groq_api_key=key).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_configured"] is configured


def test_health_does_not_expose_key():
    response = make_client(groq_api_key="secret-value").get("/health")

    assert "secret-value" not in response.text


def test_frontend_is_served():
    response = make_client().get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Research Intelligence" in response.text


def test_warm_up_builds_the_service_in_the_background(tmp_path):
    from app.api.dependencies import get_embedder
    from app.main import warm_up
    from tests.conftest import FakeEmbedder

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, data_dir=tmp_path)
    app.dependency_overrides[get_embedder] = FakeEmbedder

    warm_up(app)

    assert isinstance(app.state.embedder, FakeEmbedder)  # the real model was not loaded
    assert app.state.service.store.index.ntotal == 0
