"""Casos válidos e inválidos do schema e do verificador de evidências."""

import json

import pytest
from pydantic import ValidationError

from app.retrieval.types import RetrievedChunk
from app.validation.evidence import normalize_for_match, quote_in_text, verify_evidence
from app.validation.schemas import format_validation_error, parse_llm_answer

THRESHOLD = 0.92
FUZZY_MIN = 20

_POLICY = (
    "O controlador é a Aurora Digital Ltda., CNPJ 45.987.321/0001-10. "
    "Para exercer seus direitos, envie uma solicitação para o encarregado "
    "pelo e-mail privacidade@aurora.example em até quinze dias."
)


def _chunk(chunk_id: int = 4, content: str = _POLICY) -> RetrievedChunk:
    return RetrievedChunk(id=chunk_id, section_title="Controlador", content=content, score=0.4)


def _answer(status: str, quote: str | None, *, chunk_id: int = 4) -> str:
    evidence = []
    if quote is not None:
        evidence.append({"chunk_id": chunk_id, "quote": quote})
    return json.dumps(
        {
            "status": status,
            "confidence": "high",
            "answer": "A política identifica a controladora.",
            "evidence": evidence,
        },
        ensure_ascii=False,
    )


def test_exact_quote_ignores_case_whitespace_and_curly_quotes() -> None:
    content = 'O encarregado atende no e-mail "privacidade@aurora.example" nos dias úteis.'
    quote = "  o   encarregado atende no e-mail “privacidade@aurora.example” nos dias úteis. "
    assert quote_in_text(quote, content, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN)
    assert "aurora" in normalize_for_match("AURORA")


def test_fuzzy_match_accepts_a_small_difference_and_rejects_a_paraphrase() -> None:
    quote = _POLICY.replace("quinze", "quize")
    assert quote_in_text(quote, _POLICY, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN)
    paraphrase = "A empresa informa um canal de contato do encarregado para pedidos."
    assert not quote_in_text(paraphrase, _POLICY, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN)


def test_short_quote_does_not_use_fuzzy_match() -> None:
    content = "Canal secreto de contato interno da controladora Aurora."
    assert quote_in_text(
        "Canal secreto",
        content,
        threshold=THRESHOLD,
        fuzzy_min_chars=FUZZY_MIN,
    )
    assert not quote_in_text(
        "canal segredo",
        content,
        threshold=THRESHOLD,
        fuzzy_min_chars=FUZZY_MIN,
    )


def test_verify_evidence_accepts_a_real_quote_and_rejects_the_wrong_chunk() -> None:
    chunks = [_chunk(), _chunk(chunk_id=9, content="Texto de outra seção sem a citação.")]
    quote = "O controlador é a Aurora Digital Ltda., CNPJ 45.987.321/0001-10."
    valid = parse_llm_answer(_answer("compliant", quote))
    assert verify_evidence(valid, chunks, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN) == []

    wrong_chunk = parse_llm_answer(_answer("compliant", quote, chunk_id=9))
    errors = verify_evidence(wrong_chunk, chunks, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN)
    assert len(errors) == 1
    assert "não foi encontrada" in errors[0]

    missing = parse_llm_answer(_answer("compliant", quote, chunk_id=99))
    missing_errors = verify_evidence(
        missing, chunks, threshold=THRESHOLD, fuzzy_min_chars=FUZZY_MIN
    )
    assert "não está entre os trechos" in missing_errors[0]


def test_schema_accepts_silence_and_rejects_supported_status_without_evidence() -> None:
    silent = parse_llm_answer(_answer("not_mentioned", None))
    assert silent.evidence == []
    assert silent.status == "not_mentioned"

    fenced = "```json\n" + _answer("non_compliant", None) + "\n```"
    assert parse_llm_answer(fenced).status == "non_compliant"

    with pytest.raises(ValidationError) as captured:
        parse_llm_answer(_answer("compliant", None))
    message = format_validation_error(captured.value)
    assert "evidência literal" in message

    with pytest.raises(ValidationError):
        parse_llm_answer(_answer("invented", "citação longa o bastante para o schema"))
