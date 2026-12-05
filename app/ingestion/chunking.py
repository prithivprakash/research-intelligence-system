from collections.abc import Callable
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.loaders import Page


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None


def chunk_pages(
    pages: list[Page], count_tokens: Callable[[str], int], size: int, overlap: int
) -> list[Chunk]:
    """Split each page separately so every chunk can cite a single page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, length_function=count_tokens
    )
    return [
        Chunk(text, page.number) for page in pages for text in splitter.split_text(page.text)
    ]
