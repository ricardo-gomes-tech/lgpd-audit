"""Executa o checklist inteiro e grava o rastro de cada item.

A ordem por item é consultar, recuperar, gerar, validar e então repetir
ou concluir. A consistência roda só depois, em código.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.models import Audit, AuditItem
from app.errors import AuditError, ExtractionError
from app.ingestion.extract import extract_file, extract_text_source, extract_url
from app.ingestion.index import index_document
from app.llm.client import OllamaClient
from app.llm.prompts import PROMPT_VERSION
from app.logging_setup import audit_id_var
from app.orchestrator.answer import ItemOutcome, answer_item
from app.orchestrator.checklist import ChecklistItem, load_checklist
from app.orchestrator.consistency import ConsistencyFlag, ItemView, evaluate_consistency
from app.reports.render import AuditReport, build_report
from app.retrieval.query import vector_query_text
from app.retrieval.search import hybrid_search

logger = logging.getLogger(__name__)


def create_pending_audit(
    session: Session,
    *,
    url: str | None = None,
    text: str | None = None,
    path: str | None = None,
    source_label: str | None = None,
    settings: Settings | None = None,
) -> Audit:
    """Grava a auditoria antes do trabalho lento, para a API poder devolver o id."""
    settings = settings or get_settings()
    if url:
        source_type, source_ref = "url", url
    elif path:
        source_type, source_ref = "file", path
    elif text is not None:
        source_type, source_ref = "text", source_label or "inline"
    else:
        raise ExtractionError("Informe uma URL, um arquivo ou um texto.")

    audit = Audit(
        status="pending",
        source_type=source_type,
        source_ref=source_ref[:1000],
        input_url=url,
        input_text=text,
        input_path=path,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        prompt_version=PROMPT_VERSION,
    )
    session.add(audit)
    session.commit()
    return audit


def run_audit(
    session: Session,
    audit_id: uuid.UUID,
    *,
    settings: Settings | None = None,
    llm: OllamaClient | None = None,
) -> AuditReport:
    """Roda o checklist e devolve o relatório. A CLI grava os arquivos."""
    settings = settings or get_settings()
    owns_llm = llm is None
    llm = llm or OllamaClient(settings)
    token = audit_id_var.set(str(audit_id))
    try:
        return _run(session, audit_id, settings, llm)
    finally:
        audit_id_var.reset(token)
        if owns_llm:
            llm.close()


def _run(
    session: Session,
    audit_id: uuid.UUID,
    settings: Settings,
    llm: OllamaClient,
) -> AuditReport:
    audit = session.get(Audit, audit_id)
    if audit is None:
        raise LookupError(f"Auditoria {audit_id} não encontrada.")
    if audit.status not in {"pending", "running"}:
        raise AuditError(f"Auditoria em estado {audit.status} não pode ser executada.")

    audit.status = "running"
    audit.started_at = datetime.now(UTC)
    audit.error = None
    session.execute(delete(AuditItem).where(AuditItem.audit_id == audit_id))
    session.commit()

    try:
        text, source_type, source_ref = _load_input(audit, settings)
        document = index_document(
            session,
            text=text,
            source_type=source_type,
            source_ref=source_ref,
            embed=llm.embed,
            settings=settings,
        )
        audit.document_id = document.id
        audit.source_type = source_type
        audit.source_ref = source_ref[:1000]
        session.commit()

        checklist = load_checklist(Path(settings.checklist_path))
        outcomes = _answer_checklist(
            session,
            audit_id=audit.id,
            document_id=document.id,
            items=checklist.items,
            settings=settings,
            llm=llm,
        )
        flags = evaluate_consistency([_view(outcome) for outcome in outcomes])
        report = build_report(
            audit_id=str(audit.id),
            document_id=str(document.id),
            source_type=source_type,
            source_ref=source_ref,
            chat_model=audit.chat_model,
            embed_model=audit.embed_model,
            prompt_version=audit.prompt_version,
            checklist_disclaimer=checklist.disclaimer,
            items=[_outcome_dict(outcome) for outcome in outcomes],
            flags=[_flag_dict(flag) for flag in flags],
        )
        audit.status = "completed"
        audit.report = report.model_dump(mode="json")
        audit.finished_at = datetime.now(UTC)
        session.commit()
        logger.info("auditoria concluída")
        return report
    except Exception as exc:
        session.rollback()
        failed = session.get(Audit, audit_id)
        if failed is not None:
            failed.status = "failed"
            failed.error = str(exc)
            failed.finished_at = datetime.now(UTC)
            session.commit()
        logger.exception("auditoria falhou")
        raise


def _answer_checklist(
    session: Session,
    *,
    audit_id: uuid.UUID,
    document_id: uuid.UUID,
    items: list[ChecklistItem],
    settings: Settings,
    llm: OllamaClient,
) -> list[ItemOutcome]:
    outcomes: list[ItemOutcome] = []
    for item in items:
        logger.info("item iniciado", extra={"item_id": item.id})
        query = vector_query_text(item.question, item.search_hints)
        embedding = llm.embed([query])[0]
        chunks = hybrid_search(
            session,
            document_id=document_id,
            question=item.question,
            hints=item.search_hints,
            query_embedding=embedding,
            settings=settings,
        )
        outcome = answer_item(item=item, chunks=chunks, llm=llm, settings=settings)
        session.add(_audit_item(audit_id, outcome))
        session.commit()
        outcomes.append(outcome)
    return outcomes


def _load_input(audit: Audit, settings: Settings) -> tuple[str, str, str]:
    if audit.input_url:
        text = extract_url(audit.input_url, timeout=settings.fetch_timeout_seconds)
        return text, "url", audit.input_url
    if audit.input_path:
        text, kind = extract_file(Path(audit.input_path))
        return text, kind, audit.input_path
    if audit.input_text is not None:
        return extract_text_source(audit.input_text), "text", audit.source_ref or "inline"
    raise ExtractionError("A auditoria não tem URL, arquivo nem texto.")


def _view(outcome: ItemOutcome) -> ItemView:
    quotes = tuple(str(item["quote"]) for item in outcome.evidence)
    return ItemView(
        item_id=outcome.item_id,
        section=outcome.section,
        status=outcome.status,
        answer=outcome.answer,
        evidence_quotes=quotes,
    )


def _audit_item(audit_id: uuid.UUID, outcome: ItemOutcome) -> AuditItem:
    return AuditItem(
        audit_id=audit_id,
        item_id=outcome.item_id,
        section=outcome.section,
        question=outcome.question,
        status=outcome.status,
        confidence=outcome.confidence,
        answer=outcome.answer,
        evidence=outcome.evidence,
        attempts=outcome.attempts,
        latency_ms=outcome.latency_ms,
        prompt_text=outcome.prompt_text,
        retrieved_chunks=outcome.retrieved_chunks,
        validation_errors=outcome.validation_errors,
        attempt_log=outcome.attempt_log,
    )


def _outcome_dict(outcome: ItemOutcome) -> dict[str, object]:
    return {
        "item_id": outcome.item_id,
        "section": outcome.section,
        "question": outcome.question,
        "status": outcome.status,
        "confidence": outcome.confidence,
        "answer": outcome.answer,
        "evidence": outcome.evidence,
        "attempts": outcome.attempts,
        "latency_ms": outcome.latency_ms,
        "prompt_text": outcome.prompt_text,
        "retrieved_chunks": outcome.retrieved_chunks,
        "validation_errors": outcome.validation_errors,
        "attempt_log": outcome.attempt_log,
    }


def _flag_dict(flag: ConsistencyFlag) -> dict[str, object]:
    return {"rule_id": flag.rule_id, "message": flag.message, "item_ids": list(flag.item_ids)}
