"""Fusão de rankings pelo Reciprocal Rank Fusion.

score(d) = soma, sobre cada lista em que d aparece, de 1 / (k + rank(d)).
rank começa em 1. k = 60 é o valor usado por Cormack, Clarke e Buettcher
(SIGIR 2009). Um item que não está numa lista não ganha ponto por ela.
Empate fica com quem apareceu primeiro.
"""

from __future__ import annotations


def reciprocal_rank_fusion[T](
    rankings: list[list[T]],
    *,
    k: int = 60,
    top_n: int,
) -> list[tuple[T, float]]:
    """Devolve até `top_n` itens, do maior score para o menor."""
    if k < 1:
        raise ValueError("k do RRF deve ser pelo menos 1.")
    if top_n < 1:
        raise ValueError("top_n deve ser pelo menos 1.")

    scores: dict[T, float] = {}
    for ranking in rankings:
        seen: set[T] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return ordered[:top_n]
