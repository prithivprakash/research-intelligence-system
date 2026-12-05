"""Application settings, read from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    api_key: SecretStr = SecretStr("")  # clients send it as X-API-Key; empty disables auth
    log_level: str = "INFO"
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = Path("data")
    top_k: int = Field(default=8, ge=1, le=20)
    min_score: float = Field(default=0.55, ge=-1, le=1)  # cosine similarity
    hybrid_search: bool = True  # merge BM25 keyword search with vector search
    llm_reasoning_effort: str = "low"  # for reasoning models (gpt-oss, qwen3); saves tokens
    grade_chunks: bool = True  # ask the LLM to drop irrelevant chunks before answering
    chunk_size: int = Field(default=400, ge=50, le=510)  # tokens
    chunk_overlap: int = Field(default=60, ge=0, le=200)  # tokens
    max_upload_bytes: int = 20 * 1024 * 1024
    max_web_bytes: int = 10 * 1024 * 1024

    @model_validator(mode="after")
    def check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
