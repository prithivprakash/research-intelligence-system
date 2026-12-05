import pytest
from pydantic import SecretStr
from fastapi.testclient import TestClient


@pytest.fixture
def secured(make_app, settings) -> TestClient:
    settings.api_key = SecretStr("s3cret")
    return TestClient(make_app())


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_protected_routes_need_the_key(secured, headers):
    for method, path in [("get", "/documents"), ("post", "/query"), ("get", "/sessions/x")]:
        assert getattr(secured, method)(path, headers=headers).status_code == 401


def test_correct_key_is_accepted(secured):
    assert secured.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_health_stays_open(secured):
    assert secured.get("/health").status_code == 200


def test_no_key_configured_means_open(client):
    assert client.get("/documents").status_code == 200


def test_oversized_request_is_rejected_before_parsing(client):
    # The test settings allow 5000-byte uploads plus multipart overhead.
    response = client.post("/ingest", content=b"x" * 200_000, headers={"content-type": "text/plain"})

    assert response.status_code == 413


def test_request_id_is_returned(client):
    assert client.get("/health", headers={"X-Request-ID": "abc"}).headers["X-Request-ID"] == "abc"
    assert client.get("/health").headers["X-Request-ID"]
