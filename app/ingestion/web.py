"""Fetch a user-supplied URL without letting it reach private network addresses."""

import ipaddress
import socket
from urllib.parse import urlsplit

import httpx

from app.ingestion.errors import BadUrl, FetchFailed, IngestionError, TooLarge, UnsupportedType
from app.ingestion.loaders import Page, load_html, load_pdf, load_text, require_text

MAX_REDIRECTS = 5
USER_AGENT = "research-intelligence-system/0.1"


def _require_public_ip(address: str) -> None:
    ip = ipaddress.ip_address(address.split("%")[0])
    if not ip.is_global or ip.is_multicast:
        raise BadUrl("URL points to a non-public address")


def check_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise BadUrl("Invalid URL") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BadUrl("URL must start with http:// or https://")
    try:
        infos = socket.getaddrinfo(parts.hostname, port or 443, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise BadUrl("Could not resolve host") from exc
    for info in infos:
        _require_public_ip(info[4][0])


def fetch(url: str, max_bytes: int, transport: httpx.BaseTransport | None = None) -> tuple[str, bytes, str]:
    """Return (final_url, body, content_type)."""
    # trust_env=False: a proxy would hide the real peer address from the check below.
    with httpx.Client(
        timeout=20, trust_env=False, transport=transport, headers={"User-Agent": USER_AGENT}
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(url)  # every redirect target is checked too
            try:
                with client.stream("GET", url) as response:
                    # DNS can change between the check and the connection.
                    stream = response.extensions.get("network_stream")
                    if stream is not None:
                        peer = stream.get_extra_info("server_addr")
                        if peer:
                            _require_public_ip(peer[0])
                    if response.is_redirect:
                        url = str(response.url.join(response.headers["location"]))
                        continue
                    response.raise_for_status()
                    body = bytearray()
                    for block in response.iter_bytes():
                        body.extend(block)
                        if len(body) > max_bytes:
                            raise TooLarge(f"Page is larger than {max_bytes} bytes")
                    content_type = response.headers.get("content-type", "")
                    return url, bytes(body), content_type.split(";")[0].strip().lower()
            except IngestionError:
                raise
            except (httpx.HTTPError, httpx.InvalidURL, KeyError) as exc:
                raise FetchFailed(f"Could not fetch URL: {exc}") from exc
    raise FetchFailed("Too many redirects")


def load_url(url: str, max_bytes: int) -> list[Page]:
    _, body, content_type = fetch(url, max_bytes)
    if content_type == "application/pdf" or body.startswith(b"%PDF-"):
        pages = load_pdf(body)
    elif content_type in ("text/html", "application/xhtml+xml"):
        pages = load_html(body)
    elif content_type in ("text/plain", "text/markdown"):
        pages = load_text(body)
    else:
        raise UnsupportedType(f"Unsupported content type: {content_type or 'unknown'}")
    return require_text(pages)
