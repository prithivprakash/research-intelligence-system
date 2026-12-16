"""Fetch a user-supplied URL without letting it reach private network addresses."""

import ipaddress
import socket
import time
from urllib.parse import urlsplit

import httpx

from app.ingestion.errors import BadUrl, FetchFailed, IngestionError, TooLarge, UnsupportedType
from app.ingestion.loaders import Page, load_html, load_pdf, load_text, require_text

MAX_REDIRECTS = 5
# Journal and publisher sites often sit behind firewalls (Sucuri, Cloudflare) that
# refuse or intermittently fail requests that do not look like a browser.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 research-intelligence-system/0.1"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
RETRIES = 2  # extra attempts after a transient failure (5xx, 429, timeout, dropped connection)
RETRY_DELAY = 1.5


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


def _transient(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def fetch(
    url: str, max_bytes: int, transport: httpx.BaseTransport | None = None, retry_delay: float = RETRY_DELAY
) -> tuple[str, bytes, str]:
    """Return (final_url, body, content_type), retrying transient failures of the remote site."""
    for attempt in range(RETRIES + 1):
        try:
            return _fetch_once(url, max_bytes, transport)
        except FetchFailed as exc:
            if attempt == RETRIES or not _transient(exc.__cause__):
                raise
        time.sleep(retry_delay * (attempt + 1))
    raise AssertionError("unreachable")


def _fetch_once(url: str, max_bytes: int, transport: httpx.BaseTransport | None) -> tuple[str, bytes, str]:
    # trust_env=False: a proxy would hide the real peer address from the check below.
    with httpx.Client(timeout=30, trust_env=False, transport=transport, headers=HEADERS) as client:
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
            except httpx.HTTPStatusError as exc:
                raise FetchFailed(
                    f"The website answered HTTP {exc.response.status_code} for this URL"
                    " (it may block automated downloads; try again later or upload the file instead)"
                ) from exc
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
