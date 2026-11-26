"""O esquema declarado no modelo e na migração cobre o que a busca híbrida precisa."""

from pathlib import Path

from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.db.models import EMBEDDING_DIM, Audit, AuditItem, Chunk, Document


def test_tables_and_trace_columns() -> None:
    tables = {
        Document.__tablename__,
        Chunk.__tablename__,
        Audit.__tablename__,
        AuditItem.__tablename__,
    }
    assert tables == {"documents", "chunks", "audits", "audit_items"}
    chunk_columns = set(Chunk.__table__.c.keys())
    assert {"embedding", "tsv", "content", "section_title"} <= chunk_columns
    assert Chunk.__table__.c.embedding.type.dim == EMBEDDING_DIM
    item_columns = set(AuditItem.__table__.c.keys())
    assert {
        "prompt_text",
        "retrieved_chunks",
        "validation_errors",
        "attempt_log",
        "latency_ms",
    } <= item_columns


def test_chunk_ddl_uses_portuguese_tsvector() -> None:
    ddl = str(CreateTable(Chunk.__table__).compile(dialect=postgresql.dialect()))
    assert "to_tsvector" in ddl
    assert "portuguese" in ddl
    assert "VECTOR(768)" in ddl


def test_migration_creates_hnsw_and_gin_indexes() -> None:
    text = Path("migrations/versions/001_initial.py").read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in text
    assert "chunks_embedding_hnsw" in text
    assert 'postgresql_using="hnsw"' in text
    assert "vector_cosine_ops" in text
    assert "chunks_tsv_gin" in text
    assert 'postgresql_using="gin"' in text
    assert "portuguese" in text
