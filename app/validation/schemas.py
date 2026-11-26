"""Contrato da resposta do modelo. Saída de LLM entra aqui como dado não confiável."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Status = Literal["compliant", "partial", "non_compliant", "not_mentioned"]
Confidence = Literal["high", "medium", "low"]

_FENCE_START = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE_END = re.compile(r"\s*```$")


class EvidenceQuote(BaseModel):
    """Citação que o modelo diz ter copiado de um chunk."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: int
    quote: str = Field(min_length=8, max_length=500)


class LlmItemAnswer(BaseModel):
    """JSON pedido ao modelo. `inconclusive` não é status de modelo: o orquestrador o atribui."""

    model_config = ConfigDict(extra="ignore")

    status: Status
    confidence: Confidence
    answer: str = Field(min_length=1, max_length=600)
    evidence: list[EvidenceQuote] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_evidence_when_supported(self) -> LlmItemAnswer:
        if self.status in {"compliant", "partial"} and not self.evidence:
            raise ValueError("status compliant ou partial exige ao menos uma evidência literal")
        return self


def parse_llm_answer(raw: str) -> LlmItemAnswer:
    """Interpreta o texto do modelo. Cerca de markdown é removida antes do schema."""
    text = raw.strip()
    if text.startswith("```"):
        text = _FENCE_START.sub("", text)
        text = _FENCE_END.sub("", text)
    return LlmItemAnswer.model_validate_json(text)


def format_validation_error(exc: ValidationError) -> str:
    """Resume o erro do Pydantic para devolver ao modelo no retry."""
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"]) or "resposta"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)
