"""Configuração lida do ambiente e do arquivo .env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parâmetros do banco, do Ollama, do chunking e da validação."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://lgpd:lgpd@localhost:5432/lgpd_audit"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:7b-instruct"
    ollama_embed_model: str = "nomic-embed-text"
    embedding_dim: int = 768
    max_retries: int = Field(default=2, ge=0)
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_top_k: int = Field(default=6, ge=1)
    retrieval_candidate_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    evidence_fuzzy_threshold: float = Field(default=0.92, gt=0, le=1)
    evidence_fuzzy_min_chars: int = Field(default=20, ge=1)
    ollama_timeout_seconds: float = Field(default=180, gt=0)
    ollama_seed: int = 42
    fetch_timeout_seconds: float = Field(default=30, gt=0)
    log_level: str = "INFO"
    checklist_path: str = "checklists/lgpd.yaml"
    reports_dir: str = "reports"
    max_document_chars: int = Field(default=1_000_000, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Devolve a configuração em cache. Limpe o cache nos testes."""
    return Settings()
