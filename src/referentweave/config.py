"""Settings. Every field can be set with a ``RW_`` environment variable or ``.env``."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RW_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=0, le=65535)
    api_token: SecretStr | None = None
    cors_origins: list[str] = []
    max_upload_mb: int = Field(50, ge=1, le=2000)
    max_pages: int = Field(2000, ge=1)
    max_queue: int = Field(200, ge=1)

    device: str = "cpu"
    embed_model: str = "ibm-granite/granite-embedding-small-english-r2"
    embed_query_prefix: str = ""
    rerank_model: str = "cross-encoder/ettin-reranker-32m-v1"
    coref_model: str = "biu-nlp/f-coref"
    resolver: Literal["neural", "llm", "off"] = "neural"

    chunk_chars: int = Field(1000, ge=200, le=8000)
    min_confidence: float = Field(0.7, ge=0, le=1)
    max_links: int = Field(8, ge=0, le=50)

    candidates: int = Field(50, ge=5, le=500)
    rerank_top: int = Field(24, ge=0, le=200)
    top_k: int = Field(5, ge=1, le=20)
    rrf_k: int = Field(60, ge=1)
    min_score: float = 0.0  # reranker logit below which a passage is not evidence

    # Any OpenAI-compatible endpoint. Gemini is the default because the project began with it.
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_model: str = "gemini-3.1-flash-lite"
    llm_timeout: float = Field(60, gt=0)

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.resolver == "llm" and not self.llm_enabled:
            raise ValueError("RW_RESOLVER=llm needs RW_LLM_API_KEY (or a local RW_LLM_BASE_URL)")
        return self

    @property
    def llm_enabled(self) -> bool:
        local = any(h in self.llm_base_url for h in ("//localhost", "//127.0.0.1", "//host.docker.internal"))
        return bool(self.llm_api_key and self.llm_api_key.get_secret_value()) or local

    @property
    def fingerprint(self) -> str:
        """Changes whenever stored chunks or vectors would no longer match the settings."""
        parts = [
            "v3", self.embed_model, self.resolver,
            {"neural": self.coref_model, "llm": self.llm_model, "off": ""}[self.resolver],
            self.chunk_chars, self.min_confidence, self.max_links,
        ]  # fmt: skip
        return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


@lru_cache
def get_settings() -> Settings:
    return Settings()
