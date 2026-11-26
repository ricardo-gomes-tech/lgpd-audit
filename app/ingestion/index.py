"""Persiste o documento e os chunks já com embedding."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Chunk, Document
from app.errors import EmptyDocumentError, ExtractionError, OllamaError
from app.ingestion.chunk import chunk_embedding_text, chunk_text
from app.ingestion.embed import EmbedFn, embed_in_batches
from app.ingestion.extract import extract_text_source


def index_document(
    session: Session,
    *,
    text: str,
    source_type: str,
    source_ref: str,
    embed: EmbedFn,
    settings: Settings,
) -> Document:
    """Limpa, divide, embute e grava. O commit fica com quem chamou."""
    if len(text) > settings.max_document_chars:
        raise ExtractionError(
            f"O documento tem {len(text)} caracteres e o limite é {settings.max_document_chars}."
        )
    prepared = extract_text_source(text)
    drafts = chunk_text(
        prepared,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    if not drafts:
        raise EmptyDocumentError("O documento não gerou trechos depois da divisão.")

    vectors = embed_in_batches(
        [chunk_embedding_text(draft) for draft in drafts],
        embed,
    )
    for vector in vectors:
        if len(vector) != settings.embedding_dim:
            raise OllamaError(
                f"O embedding tem dimensão {len(vector)} e a configuração espera "
                f"{settings.embedding_dim}. Ajuste EMBEDDING_DIM ou o modelo."
            )

    document = Document(
        source_type=source_type,
        source_ref=source_ref[:1000],
        title=_guess_title(prepared),
        raw_text=prepared,
    )
    session.add(document)
    session.flush()
    for draft, vector in zip(drafts, vectors, strict=True):
        session.add(
            Chunk(
                document_id=document.id,
                chunk_index=draft.index,
                section_title=draft.section_title,
                content=draft.content,
                embedding=vector,
            )
        )
    session.flush()
    return document


def _guess_title(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:300]
    return None
