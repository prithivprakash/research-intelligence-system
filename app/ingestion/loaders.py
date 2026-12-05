"""Turn files and web pages into plain text, keeping PDF page numbers."""

import io
import unicodedata
from dataclasses import dataclass
from pathlib import PurePath

import trafilatura
from pypdf import PdfReader

from app.ingestion.errors import IngestionError, UnsupportedType

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
HTML_SUFFIXES = {".html", ".htm"}


@dataclass(frozen=True)
class Page:
    text: str
    number: int | None = None  # 1-based; only set for PDFs


def load_pdf(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [
            Page(text, number)
            for number, page in enumerate(reader.pages, start=1)
            if (text := _clean(page.extract_text() or ""))
        ]
    except Exception as exc:  # pypdf raises many types on malformed input
        raise IngestionError(f"Could not read PDF: {exc}") from exc


def load_text(data: bytes) -> list[Page]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError("Text files must be UTF-8 encoded") from exc
    return _single_page(text)


def load_html(data: bytes) -> list[Page]:
    return _single_page(trafilatura.extract(data) or "")


def load_file(filename: str, data: bytes) -> list[Page]:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        pages = load_pdf(data)
    elif suffix in TEXT_SUFFIXES:
        pages = load_text(data)
    elif suffix in HTML_SUFFIXES:
        pages = load_html(data)
    else:
        raise UnsupportedType(f"Unsupported file type: {suffix or 'no extension'}")
    return require_text(pages)


def require_text(pages: list[Page]) -> list[Page]:
    if not pages:
        raise IngestionError("No extractable text (scanned PDFs need OCR first)")
    return pages


def _single_page(text: str) -> list[Page]:
    text = _clean(text)
    return [Page(text)] if text else []


def normalize(text: str) -> str:
    """NFKC turns PDF ligatures and other compatibility characters into plain letters
    (the "ﬁ" ligature becomes "fi"), so search and embeddings see ordinary words."""
    return unicodedata.normalize("NFKC", text)


def _clean(text: str) -> str:
    # NULs and lone surrogates can come out of PDF extraction and break storage.
    text = normalize(text.replace("\x00", ""))
    return text.encode("utf-8", "ignore").decode("utf-8").strip()
