"""Uma volta do loop: gerar, validar e repetir com o erro, ou concluir.

O modelo não escolhe `inconclusive`. Esse estado só aparece quando as
tentativas acabam sem uma resposta que passe no schema e na evidência.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from app.config import Settings
from app.errors import OllamaConnectionError, OllamaModelError
from app.llm.prompts import build_messages
from app.orchestrator.checklist import ChecklistItem
from app.retrieval.types import RetrievedChunk
from app.validation.evidence import verify_evidence
from app.validation.schemas import LlmItemAnswer, format_validation_error, parse_llm_answer

logger = logging.getLogger(__name__)

INCONCLUSIVE_ANSWER = (
    "Não foi possível validar uma resposta fundamentada nos trechos recuperados "
    "depois de esgotar as tentativas. O item fica inconclusivo; nada foi inferido."
)
_RAW_LIMIT = 8_000
_PROMPT_LIMIT = 20_000


class ChatClient(Protocol):
    """Mínimo que o loop precisa do cliente do Ollama."""

    def chat(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str: ...


@dataclass(frozen=True)
class ItemOutcome:
    """Resultado de um item, incluindo o rastro para auditoria posterior."""

    item_id: str
    section: str
    question: str
    status: str
    confidence: str | None
    answer: str
    evidence: list[dict[str, Any]]
    attempts: int
    latency_ms: int
    prompt_text: str
    retrieved_chunks: list[dict[str, Any]]
    validation_errors: list[str]
    attempt_log: list[dict[str, Any]]


def answer_item(
    *,
    item: ChecklistItem,
    chunks: list[RetrievedChunk],
    llm: ChatClient,
    settings: Settings,
) -> ItemOutcome:
    """Consulta o modelo até `1 + max_retries`. Esgotado o limite, devolve inconclusivo."""
    schema = LlmItemAnswer.model_json_schema()
    errors: list[str] = []
    attempt_log: list[dict[str, Any]] = []
    last_prompt = ""
    parsed: LlmItemAnswer | None = None
    started = time.perf_counter()
    attempts_used = 0
    total_attempts = settings.max_retries + 1

    for attempt in range(1, total_attempts + 1):
        attempts_used = attempt
        messages = build_messages(
            item_id=item.id,
            section=item.section,
            question=item.question,
            guidance=item.guidance,
            chunks=chunks,
            validation_error="\n".join(errors) if errors else None,
        )
        last_prompt = messages[-1]["content"]
        attempt_started = time.perf_counter()
        raw: str | None = None
        try:
            raw = llm.chat(messages, schema)
            candidate = parse_llm_answer(raw)
            evidence_errors = verify_evidence(
                candidate,
                chunks,
                threshold=settings.evidence_fuzzy_threshold,
                fuzzy_min_chars=settings.evidence_fuzzy_min_chars,
            )
            if evidence_errors:
                raise ValueError("\n".join(evidence_errors))
        except (OllamaConnectionError, OllamaModelError):
            raise
        except Exception as exc:
            error = _error_text(exc)
            errors.append(error)
            attempt_log.append(_attempt(attempt, raw, error, attempt_started))
            logger.info(
                "resposta rejeitada",
                extra={"item_id": item.id, "attempt": attempt},
            )
            continue

        parsed = candidate
        attempt_log.append(_attempt(attempt, raw, None, attempt_started))
        break

    retrieved = [_chunk_payload(chunk) for chunk in chunks]
    common = {
        "item_id": item.id,
        "section": item.section,
        "question": item.question,
        "attempts": attempts_used,
        "latency_ms": _elapsed_ms(started),
        "prompt_text": _clip(last_prompt, _PROMPT_LIMIT) or "",
        "retrieved_chunks": retrieved,
        "validation_errors": errors,
        "attempt_log": attempt_log,
    }
    if parsed is None:
        logger.info("item inconclusivo", extra={"item_id": item.id, "attempt": attempts_used})
        return ItemOutcome(
            status="inconclusive",
            confidence=None,
            answer=INCONCLUSIVE_ANSWER,
            evidence=[],
            **common,
        )
    logger.info("item validado", extra={"item_id": item.id, "attempt": attempts_used})
    return ItemOutcome(
        status=parsed.status,
        confidence=parsed.confidence,
        answer=parsed.answer,
        evidence=[quote.model_dump() for quote in parsed.evidence],
        **common,
    )


def _attempt(number: int, raw: str | None, error: str | None, started: float) -> dict[str, Any]:
    return {
        "attempt": number,
        "raw_response": _clip(raw, _RAW_LIMIT),
        "error": error,
        "latency_ms": _elapsed_ms(started),
    }


def _error_text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return format_validation_error(exc)
    return str(exc)


def _chunk_payload(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "section_title": chunk.section_title,
        "content": chunk.content,
        "score": chunk.score,
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _clip(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    if len(value) <= limit:
        return value
    return value[:limit]
