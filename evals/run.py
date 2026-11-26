"""Roda o checklist nas políticas rotuladas e grava as métricas reais.

Exige Postgres migrado e Ollama no host, com os modelos do .env.
Não inventa número: se o modelo ou o banco não respondem, o comando para
e não escreve arquivo em evals/results/.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from app.config import Settings, get_settings
from app.db.session import database_reachable, session_scope
from app.errors import AuditError, OllamaError
from app.llm.prompts import PROMPT_VERSION
from app.logging_setup import configure_logging
from app.orchestrator.runner import create_pending_audit, run_audit
from app.validation.evidence import quote_in_text
from evals.metrics import (
    average_attempts,
    evidence_validity,
    inconclusive_rate,
    mean_document_latency_ms,
    result_path,
    status_accuracy,
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"
ALLOWED = {"compliant", "partial", "non_compliant", "not_mentioned"}


def main() -> int:
    settings = get_settings()
    configure_logging(settings)
    if not database_reachable():
        print(
            "Postgres indisponível. Suba o banco com `make up` e aplique `make migrate`.",
            file=sys.stderr,
        )
        return 1

    policies = _load_dataset()
    per_policy: list[dict[str, object]] = []
    pairs: list[tuple[str, str]] = []
    quote_flags: list[bool | None] = []
    statuses: list[str] = []
    attempts: list[int] = []
    document_latency: list[int] = []

    try:
        for policy in policies:
            outcome = _audit_policy(policy, settings)
            per_policy.append(outcome)
            for item in outcome["items"]:
                assert isinstance(item, dict)
                pairs.append((str(item["expected"]), str(item["predicted"])))
                statuses.append(str(item["predicted"]))
                attempts.append(int(item["attempts"]))
                evidence_valid = item["evidence_valid"]
                if isinstance(evidence_valid, bool) or evidence_valid is None:
                    quote_flags.append(evidence_valid)
            document_latency.append(int(outcome["latency_ms"]))
    except (AuditError, OllamaError, OSError) as exc:
        print(f"Avaliação interrompida: {exc}", file=sys.stderr)
        return 1

    metrics = {
        "status_accuracy": status_accuracy(pairs),
        "evidence_validity": evidence_validity(quote_flags),
        "inconclusive_rate": inconclusive_rate(statuses),
        "average_attempts": average_attempts(attempts),
        "mean_document_latency_ms": mean_document_latency_ms(document_latency),
    }
    payload = {
        "model": settings.ollama_chat_model,
        "embed_model": settings.ollama_embed_model,
        "prompt_version": PROMPT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "policies": per_policy,
    }
    destination = result_path(RESULTS, settings.ollama_chat_model, PROMPT_VERSION)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file": str(destination), "metrics": metrics}, ensure_ascii=False, indent=2))
    return 0


def _audit_policy(policy: dict[str, object], settings: Settings) -> dict[str, object]:
    text = str(policy["text"])
    expected = policy["expected"]
    assert isinstance(expected, dict)
    with session_scope() as session:
        audit = create_pending_audit(
            session,
            text=text,
            source_label=f"eval:{policy['id']}",
            settings=settings,
        )
        report = run_audit(session, audit.id, settings=settings)
    items: list[dict[str, object]] = []
    latency = 0
    for finding in report.findings:
        predicted = finding.status
        quotes = [quote.quote for quote in finding.evidence]
        valid: bool | None
        if not quotes:
            valid = None
        else:
            valid = all(
                quote_in_text(
                    quote,
                    text,
                    threshold=settings.evidence_fuzzy_threshold,
                    fuzzy_min_chars=settings.evidence_fuzzy_min_chars,
                )
                for quote in quotes
            )
        latency += finding.latency_ms
        items.append(
            {
                "item_id": finding.item_id,
                "expected": expected[finding.item_id],
                "predicted": predicted,
                "attempts": finding.attempts,
                "evidence_valid": valid,
            }
        )
    return {"id": policy["id"], "latency_ms": latency, "items": items}


def _load_dataset() -> list[dict[str, object]]:
    raw = yaml.safe_load((DATASET / "labels.yaml").read_text(encoding="utf-8"))
    policies: list[dict[str, object]] = []
    for row in raw["policies"]:
        expected = row["expected"]
        unknown = set(expected.values()) - ALLOWED
        if unknown:
            raise ValueError(f"Rótulo inválido em {row['id']}: {sorted(unknown)}")
        text = (DATASET / row["file"]).read_text(encoding="utf-8")
        policies.append(
            {
                "id": row["id"],
                "title": row["title"],
                "text": text,
                "expected": expected,
            }
        )
    return policies


if __name__ == "__main__":
    sys.exit(main())
