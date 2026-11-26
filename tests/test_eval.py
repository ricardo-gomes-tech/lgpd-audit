"""Métricas puras e cobertura dos rótulos. Não chama Ollama."""

from pathlib import Path

import yaml

from app.orchestrator.checklist import load_checklist
from evals.metrics import (
    average_attempts,
    evidence_validity,
    inconclusive_rate,
    mean_document_latency_ms,
    result_filename,
    status_accuracy,
)

ALLOWED = {"compliant", "partial", "non_compliant", "not_mentioned"}


def test_metrics_match_the_defined_formulas() -> None:
    assert status_accuracy([("compliant", "compliant"), ("partial", "non_compliant")]) == 0.5
    assert evidence_validity([True, False, None]) == 0.5
    assert evidence_validity([None, None]) is None
    assert inconclusive_rate(["compliant", "inconclusive", "inconclusive", "partial"]) == 0.5
    assert average_attempts([1, 2, 3]) == 2
    assert mean_document_latency_ms([100, 300]) == 200
    assert result_filename("qwen2.5:7b-instruct", "v1") == "qwen2.5_7b-instruct__v1.json"


def test_labeled_policies_cover_the_checklist() -> None:
    checklist = load_checklist(Path("checklists/lgpd.yaml"))
    ids = {item.id for item in checklist.items}
    raw = yaml.safe_load(Path("evals/dataset/labels.yaml").read_text(encoding="utf-8"))
    seen: set[str] = set()
    for policy in raw["policies"]:
        assert policy["id"] not in seen
        seen.add(policy["id"])
        text = Path("evals/dataset") / policy["file"]
        assert text.is_file()
        assert "fictíc" in text.read_text(encoding="utf-8").casefold()
        assert set(policy["expected"]) == ids
        assert set(policy["expected"].values()) <= ALLOWED
    assert seen == {"completa", "parcial", "fraca"}
