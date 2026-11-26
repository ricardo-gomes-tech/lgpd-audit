"""Defaults da configuração, sem depender de um .env local."""

from app.config import Settings


def test_defaults_match_the_local_stack() -> None:
    settings = Settings(_env_file=None)
    assert settings.ollama_chat_model == "qwen2.5:7b-instruct"
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert settings.embedding_dim == 768
    assert settings.max_retries == 2
    assert settings.evidence_fuzzy_threshold == 0.92
    assert settings.rrf_k == 60
    assert "postgresql+psycopg://" in settings.database_url


def test_environment_overrides_defaults(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "outro-modelo")
    monkeypatch.setenv("MAX_RETRIES", "4")
    settings = Settings(_env_file=None)
    assert settings.ollama_chat_model == "outro-modelo"
    assert settings.max_retries == 4
