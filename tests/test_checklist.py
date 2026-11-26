"""O checklist cobre os temas pedidos e não repete id."""

from pathlib import Path

import pytest

from app.orchestrator.checklist import load_checklist

REQUIRED_IDS = {
    "controller.identification",
    "data.collected",
    "purposes",
    "legal_bases",
    "sharing.third_parties",
    "transfer.international",
    "retention",
    "rights.list",
    "rights.exercise",
    "dpo.contact",
    "security.measures",
    "cookies",
    "children.data",
    "policy.updated_at",
}


def test_lgpd_checklist_covers_the_transparency_topics() -> None:
    checklist = load_checklist(Path("checklists/lgpd.yaml"))
    assert 12 <= len(checklist.items) <= 15
    assert {item.id for item in checklist.items} == REQUIRED_IDS
    disclaimer = checklist.disclaimer.casefold()
    assert "parecer jurídico" in disclaimer
    for item in checklist.items:
        assert item.question
        assert item.guidance.strip()
        assert item.search_hints
        assert not item.question.lower().startswith("does ")


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "checklist.yaml"
    path.write_text(
        """
id: demo
title: Demo
disclaimer: Não é parecer.
items:
  - id: same
    section: a
    question: Pergunta um?
    search_hints: [um]
    guidance: Critério.
  - id: same
    section: b
    question: Pergunta dois?
    search_hints: [dois]
    guidance: Critério.
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repetidos"):
        load_checklist(path)
