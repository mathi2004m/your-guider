"""Application settings, loaded from environment variables (or a local .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Looks in the backend folder and the repo root, so `.env` works wherever uvicorn is started.
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    # --- paths -------------------------------------------------------------
    data_dir: Path = Path("data")
    sample_docs_dir: Path = Path("sample_docs")
    static_dir: Path = Path("static")
    seed_samples: bool = True

    # --- models ------------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    model_cache_dir: str | None = None

    # --- LLM (provider API keys are read by the provider SDKs themselves:
    #     GROQ_API_KEY, GOOGLE_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY) ----
    llm_provider: Literal["groq", "google", "anthropic", "openai"] = "groq"
    llm_model: str | None = None
    llm_max_tokens: int = 1500  # reasoning models spend part of this on thinking
    groq_api_key: str | None = None
    google_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    # --- chunking ----------------------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 120

    # --- retrieval ---------------------------------------------------------
    dense_k: int = 20
    sparse_k: int = 20
    fused_k: int = 20
    rerank_top_n: int = 5
    # Cross-encoder scores are in [0, 1]. Below this the question is treated as
    # "not answerable from the documents" and the LLM is never called.
    min_rerank_score: float = 0.02

    # --- citation verification --------------------------------------------
    lexical_min: float = 0.5
    semantic_min: float = 0.72

    # --- public-demo guard rails ------------------------------------------
    max_upload_mb: int = 5
    max_user_documents: int = 10
    allow_uploads: bool = True
    chat_rate_per_minute: int = 15


@lru_cache
def get_settings() -> Settings:
    return Settings()
