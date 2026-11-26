"""Monta o texto de cada perna da busca híbrida.

A perna vetorial recebe a pergunta e os termos de apoio, porque o embedding
aproveita a frase inteira. A perna textual usa só os search_hints unidos por
OR (`websearch_to_tsquery`), para um termo presente no documento bastar.
"""

from __future__ import annotations


def vector_query_text(question: str, hints: list[str]) -> str:
    """Texto que será embutido para a busca por similaridade."""
    parts = [question.strip(), *[hint.strip() for hint in hints if hint.strip()]]
    return " ".join(part for part in parts if part)


def keyword_query_text(question: str, hints: list[str]) -> str:
    """Consulta no formato do `websearch_to_tsquery`, com OR entre os termos."""
    terms = [_quote_hint(hint) for hint in hints if hint.strip()]
    if terms:
        return " OR ".join(terms)
    return question.strip()


def _quote_hint(hint: str) -> str:
    cleaned = " ".join(hint.split())
    if " " in cleaned:
        return f'"{cleaned}"'
    return cleaned
