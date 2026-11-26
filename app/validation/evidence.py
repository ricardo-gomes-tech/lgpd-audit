"""Confere se cada citação existe no chunk indicado.

A comparação normaliza espaços e caixa, inclusive aspas curvas. Acento não é
removido. Se não houver substring exata, uma citação com pelo menos
`fuzzy_min_chars` pode passar quando a melhor janela do chunk atinge
`threshold` (padrão 0.92) no SequenceMatcher. Abaixo disso a citação é rejeitada.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from app.retrieval.types import RetrievedChunk
from app.validation.schemas import LlmItemAnswer

_SPACES = re.compile(r"\s+")


def verify_evidence(
    answer: LlmItemAnswer,
    chunks: list[RetrievedChunk],
    *,
    threshold: float,
    fuzzy_min_chars: int,
) -> list[str]:
    """Erros em português, um por citação inválida. Lista vazia significa que passou."""
    by_id = {chunk.id: chunk for chunk in chunks}
    errors: list[str] = []
    for index, item in enumerate(answer.evidence, start=1):
        chunk = by_id.get(item.chunk_id)
        if chunk is None:
            errors.append(
                f"Evidência {index}: chunk_id {item.chunk_id} não está entre os trechos "
                "recuperados."
            )
            continue
        if not quote_in_text(
            item.quote,
            chunk.content,
            threshold=threshold,
            fuzzy_min_chars=fuzzy_min_chars,
        ):
            errors.append(
                f"Evidência {index}: a citação não foi encontrada no chunk {item.chunk_id}. "
                "Copie um trecho literal, sem paráfrase. "
                f"Citação rejeitada: {item.quote[:180]}"
            )
    return errors


def quote_in_text(
    quote: str,
    text: str,
    *,
    threshold: float,
    fuzzy_min_chars: int,
) -> bool:
    """True se a citação está no texto, exata depois da normalização ou quase igual."""
    normalized_quote = normalize_for_match(quote)
    normalized_text = normalize_for_match(text)
    if not normalized_quote:
        return False
    if normalized_quote in normalized_text:
        return True
    if len(normalized_quote) < fuzzy_min_chars:
        return False
    return _best_ratio(normalized_quote, normalized_text) >= threshold


def normalize_for_match(value: str) -> str:
    """Caixa, espaços e aspas. Acentos permanecem, de propósito."""
    folded = (
        value.replace("\u00a0", " ")
        .replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .replace("‘", "'")
    )
    return _SPACES.sub(" ", folded.casefold()).strip()


def _best_ratio(quote: str, text: str) -> float:
    if len(text) <= len(quote) + 10:
        return SequenceMatcher(None, quote, text).ratio()
    match = SequenceMatcher(None, quote, text).find_longest_match(0, len(quote), 0, len(text))
    if match.size == 0:
        return 0.0
    start = max(0, match.b - 20)
    end = min(len(text), match.b + len(quote) + 20)
    return _window_ratio(quote, text[start:end])


def _window_ratio(quote: str, region: str) -> float:
    if len(region) <= len(quote):
        return SequenceMatcher(None, quote, region).ratio()
    best = 0.0
    quote_len = len(quote)
    step = max(4, quote_len // 25)
    for size in (quote_len, max(quote_len - 8, 1), quote_len + 8):
        if size > len(region):
            continue
        for index in range(0, len(region) - size + 1, step):
            ratio = SequenceMatcher(None, quote, region[index : index + size]).ratio()
            if ratio > best:
                best = ratio
            if best >= 0.999:
                return best
    return best
