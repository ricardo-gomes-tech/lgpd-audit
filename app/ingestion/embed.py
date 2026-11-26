"""Gera embeddings em lotes. O cliente HTTP entra só como função."""

from __future__ import annotations

from collections.abc import Callable

from app.errors import OllamaError

EmbedFn = Callable[[list[str]], list[list[float]]]


def embed_in_batches(
    texts: list[str],
    embed: EmbedFn,
    *,
    batch_size: int = 16,
) -> list[list[float]]:
    """Chama `embed` em fatias e devolve um vetor para cada texto, na mesma ordem."""
    if batch_size < 1:
        raise ValueError("batch_size deve ser pelo menos 1.")
    if not texts:
        return []

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        produced = embed(batch)
        if len(produced) != len(batch):
            raise OllamaError(
                "O modelo de embedding devolveu "
                f"{len(produced)} vetores para um lote de {len(batch)} textos."
            )
        vectors.extend(produced)
    return vectors
