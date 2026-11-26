"""Métricas da avaliação. Não chamam modelo nem banco.

A acurácia é micro: cada item de cada política pesa igual.
A validade de evidência só entra quando a resposta trouxe ao menos uma citação.
Inconclusivo conta como erro de status se o rótulo for outro, e entra na taxa
de inconclusivos. A latência média é a média da soma das latências dos itens
de cada documento.
"""

from __future__ import annotations

import re
from pathlib import Path


def status_accuracy(pairs: list[tuple[str, str]]) -> float:
    """Fração de pares (esperado, previsto) com o mesmo status."""
    if not pairs:
        return 0.0
    hits = sum(expected == predicted for expected, predicted in pairs)
    return hits / len(pairs)


def evidence_validity(quote_groups_valid: list[bool | None]) -> float | None:
    """Fração de respostas com citação em que todas as quotes estão na fonte.

    `None` significa resposta sem citação e fica de fora da conta.
    """
    checked = [valid for valid in quote_groups_valid if valid is not None]
    if not checked:
        return None
    return sum(checked) / len(checked)


def inconclusive_rate(statuses: list[str]) -> float:
    """Fração de itens marcados como inconclusive."""
    if not statuses:
        return 0.0
    return sum(status == "inconclusive" for status in statuses) / len(statuses)


def average_attempts(attempts: list[int]) -> float:
    """Média de tentativas por item, incluindo a primeira."""
    if not attempts:
        return 0.0
    return sum(attempts) / len(attempts)


def mean_document_latency_ms(per_document_ms: list[int]) -> float:
    """Média, entre documentos, da soma das latências dos itens."""
    if not per_document_ms:
        return 0.0
    return sum(per_document_ms) / len(per_document_ms)


def result_filename(model: str, prompt_version: str) -> str:
    """Nome estável: o `:` do modelo vira `_` para o arquivo não quebrar no disco."""
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    safe_prompt = re.sub(r"[^A-Za-z0-9._-]+", "_", prompt_version)
    return f"{safe_model}__{safe_prompt}.json"


def result_path(directory: Path, model: str, prompt_version: str) -> Path:
    return directory / result_filename(model, prompt_version)
