"""Retry com o erro exato, inconclusivo sem inventar resposta, e falha de conexão."""

import json

import pytest

from app.config import Settings
from app.errors import OllamaConnectionError
from app.orchestrator.answer import INCONCLUSIVE_ANSWER, answer_item
from app.orchestrator.checklist import ChecklistItem
from app.retrieval.types import RetrievedChunk

QUOTE = "O controlador é a Aurora Digital Ltda., CNPJ 45.987.321/0001-10."
CHUNK = RetrievedChunk(id=4, section_title="Controlador", content=QUOTE, score=0.5)
ITEM = ChecklistItem(
    id="controller.identification",
    section="controlador",
    question="A política identifica o controlador?",
    search_hints=["controlador"],
    guidance="Atendido quando há nome e documento.",
)


class ScriptedChat:
    def __init__(self, responses: list[object]) -> None:
        self._responses = responses
        self.prompts: list[str] = []
        self.schemas: list[dict] = []

    def chat(self, messages: list[dict[str, str]], schema: dict) -> str:
        self.prompts.append(messages[-1]["content"])
        self.schemas.append(schema)
        response = self._responses[len(self.prompts) - 1]
        if isinstance(response, Exception):
            raise response
        assert isinstance(response, str)
        return response


def test_retries_send_the_validation_error_and_then_accept_a_real_quote() -> None:
    invented = "texto inventado que nao existe no chunk original"
    chat = ScriptedChat(
        [
            "isto nao e json",
            _payload("compliant", invented, answer="RESPOSTA INVENTADA"),
            _payload("compliant", QUOTE, answer="A Aurora é a controladora."),
        ]
    )
    outcome = answer_item(
        item=ITEM,
        chunks=[CHUNK],
        llm=chat,
        settings=Settings(_env_file=None, max_retries=2),
    )
    assert outcome.status == "compliant"
    assert outcome.attempts == 3
    assert outcome.answer == "A Aurora é a controladora."
    assert outcome.evidence == [{"chunk_id": 4, "quote": QUOTE}]
    assert len(outcome.validation_errors) == 2
    assert "não foi encontrada" in chat.prompts[2]
    assert outcome.retrieved_chunks[0]["id"] == 4
    assert outcome.prompt_text
    assert outcome.attempt_log[2]["error"] is None
    assert "properties" in chat.schemas[0]


def test_exhausted_retries_are_inconclusive_and_do_not_keep_the_model_text() -> None:
    chat = ScriptedChat(
        [
            _payload(
                "compliant",
                "citação falsa inventada pelo modelo",
                answer="RESPOSTA INVENTADA",
            ),
            _payload(
                "compliant",
                "outra citação que também não existe",
                answer="RESPOSTA INVENTADA",
            ),
        ]
    )
    outcome = answer_item(
        item=ITEM,
        chunks=[CHUNK],
        llm=chat,
        settings=Settings(_env_file=None, max_retries=1),
    )
    assert outcome.status == "inconclusive"
    assert outcome.confidence is None
    assert outcome.answer == INCONCLUSIVE_ANSWER
    assert outcome.evidence == []
    assert outcome.attempts == 2
    assert "RESPOSTA INVENTADA" not in outcome.answer
    assert len(outcome.attempt_log) == 2


def test_connection_error_stops_the_item_instead_of_guessing() -> None:
    chat = ScriptedChat([OllamaConnectionError("Ollama fora do ar.")])
    with pytest.raises(OllamaConnectionError):
        answer_item(item=ITEM, chunks=[CHUNK], llm=chat, settings=Settings(_env_file=None))
    assert len(chat.prompts) == 1


def _payload(status: str, quote: str, *, answer: str) -> str:
    return json.dumps(
        {
            "status": status,
            "confidence": "high",
            "answer": answer,
            "evidence": [{"chunk_id": 4, "quote": quote}],
        },
        ensure_ascii=False,
    )
