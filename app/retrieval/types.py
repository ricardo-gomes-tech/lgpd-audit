"""Trecho devolvido pela busca, já com o score da fusão."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk recuperado. `score` é o valor do Reciprocal Rank Fusion, maior é melhor."""

    id: int
    section_title: str | None
    content: str
    score: float
