import httpx
import pytest

from app.ingestion import web
from app.ingestion.errors import BadUrl, TooLarge


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a",
        "http://127.0.0.1/",
        "http://localhost:8000/health",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0/",
        "http://example.com:99999/",
    ],
)
def test_unsafe_urls_are_rejected(url):
    with pytest.raises(BadUrl):
        web.check_url(url)


def test_url_endpoint_rejects_private_address(client):
    assert client.post("/ingest", data={"url": "http://127.0.0.1/"}).status_code == 400


# 93.184.216.34 is a public literal, so these need no DNS or network.
def test_redirect_to_private_address_is_blocked():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})
    )
    with pytest.raises(BadUrl):
        web.fetch("http://93.184.216.34/", 1000, transport)


def test_oversized_page_is_rejected():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"a" * 1001))
    with pytest.raises(TooLarge):
        web.fetch("http://93.184.216.34/", 1000, transport)
