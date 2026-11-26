"""Carrega o checklist em YAML. O arquivo é a especificação, não código."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ChecklistItem(BaseModel):
    """Uma pergunta do checklist, com termos para a busca e o critério de atendimento."""

    id: str
    section: str
    question: str
    search_hints: list[str] = Field(min_length=1)
    guidance: str


class Checklist(BaseModel):
    """Conjunto versionado de itens. O aviso deixa claro que não é parecer jurídico."""

    id: str
    title: str
    disclaimer: str
    items: list[ChecklistItem]


def load_checklist(path: Path) -> Checklist:
    """Lê o YAML e recusa id repetido."""
    if not path.is_file():
        raise FileNotFoundError(f"Checklist não encontrado: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    checklist = Checklist.model_validate(raw)
    ids = [item.id for item in checklist.items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"O checklist {path} tem ids repetidos.")
    return checklist
