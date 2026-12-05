from functools import cached_property
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...
    def count_tokens(self, text: str) -> int: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


# BGE models retrieve better when short queries carry this prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    """Local embeddings. The model is downloaded and loaded on first use."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer  # slow import

        return SentenceTransformer(self.model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer.tokenize(text))

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (1, dimension) array."""
        prefix = BGE_QUERY_PREFIX if "bge-" in self.model_name.lower() else ""
        return self.embed([prefix + text])
