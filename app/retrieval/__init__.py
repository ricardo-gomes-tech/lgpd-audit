"""Busca híbrida: similaridade vetorial, texto em português e fusão por rank."""

from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.search import hybrid_search
from app.retrieval.types import RetrievedChunk

__all__ = ["RetrievedChunk", "hybrid_search", "reciprocal_rank_fusion"]
