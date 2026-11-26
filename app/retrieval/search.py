"""Busca vetorial, busca textual e a fusão das duas listas."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Chunk
from app.retrieval.query import keyword_query_text
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.types import RetrievedChunk


def hybrid_search(
    session: Session,
    *,
    document_id: uuid.UUID,
    question: str,
    hints: list[str],
    query_embedding: list[float],
    settings: Settings,
) -> list[RetrievedChunk]:
    """Recupera os trechos de um documento e devolve os melhores depois do RRF.

    Cada perna contribui com até `retrieval_candidate_k` ids. A fusão fica
    com `retrieval_top_k`. Se uma perna não achar nada, a outra decide sozinha.
    """
    vector_ids = _ids(
        session,
        _vector_stmt(document_id, query_embedding, settings.retrieval_candidate_k),
    )
    keyword_ids = _ids(
        session,
        _keyword_stmt(
            document_id,
            keyword_query_text(question, hints),
            settings.retrieval_candidate_k,
        ),
    )
    fused = reciprocal_rank_fusion(
        [vector_ids, keyword_ids],
        k=settings.rrf_k,
        top_n=settings.retrieval_top_k,
    )
    if not fused:
        return []

    wanted = [chunk_id for chunk_id, _score in fused]
    rows = session.scalars(select(Chunk).where(Chunk.id.in_(wanted))).all()
    by_id = {row.id: row for row in rows}
    return [
        RetrievedChunk(
            id=chunk_id,
            section_title=by_id[chunk_id].section_title,
            content=by_id[chunk_id].content,
            score=score,
        )
        for chunk_id, score in fused
        if chunk_id in by_id
    ]


def _ids(session: Session, statement) -> list[int]:
    return [int(chunk_id) for chunk_id in session.scalars(statement).all()]


def _vector_stmt(document_id: uuid.UUID, embedding: list[float], limit: int):
    distance = Chunk.embedding.cosine_distance(embedding)
    return select(Chunk.id).where(Chunk.document_id == document_id).order_by(distance).limit(limit)


def _keyword_stmt(document_id: uuid.UUID, query_text: str, limit: int):
    tsquery = func.websearch_to_tsquery("portuguese", query_text)
    return (
        select(Chunk.id)
        .where(Chunk.document_id == document_id)
        .where(Chunk.tsv.op("@@")(tsquery))
        .order_by(func.ts_rank_cd(Chunk.tsv, tsquery).desc())
        .limit(limit)
    )
