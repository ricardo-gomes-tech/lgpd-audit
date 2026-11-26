"""Cliente do Ollama e o prompt versionado, sem subir o serviço."""

import json

import httpx
import pytest

from app.config import Settings
from app.errors import (
    OllamaConnectionError,
    OllamaError,
    OllamaModelError,
    OllamaTimeoutError,
)
from app.llm.client import OllamaClient
from app.llm.prompts import PROMPT_VERSION, build_messages
from app.retrieval.types import RetrievedChunk


def test_prompt_is_portuguese_and_versioned() -> None:
    chunk = RetrievedChunk(
        id=7,
        section_title="Controlador",
        content="A Aurora é a controladora.",
        score=0.2,
    )
    messages = build_messages(
        item_id="controller.identification",
        section="controlador",
        question="A política identifica o controlador?",
        guidance="Atendido quando há nome e contato.",
        chunks=[chunk],
    )
    assert PROMPT_VERSION == "v1"
    assert "português" in messages[0]["content"]
    user = messages[1]["content"]
    assert "controller.identification" in user
    assert "A política identifica o controlador?" in user
    assert "chunk_id=7" in user
    assert "A Aurora é a controladora." in user
    assert "compliant" in user
    assert "Erro de validação" not in user

    retried = build_messages(
        item_id="controller.identification",
        section="controlador",
        question="A política identifica o controlador?",
        guidance="Atendido quando há nome e contato.",
        chunks=[],
        validation_error="citação não encontrada",
    )
    assert "citação não encontrada" in retried[1]["content"]
    assert "(nenhum trecho recuperado)" in retried[1]["content"]


def test_chat_sends_schema_and_returns_content() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        body = {"message": {"role": "assistant", "content": '{"ok": true}'}}
        return httpx.Response(200, json=body)

    client = _client(handler)
    raw = client.chat([{"role": "user", "content": "oi"}], {"type": "object"})
    client.close()
    assert raw == '{"ok": true}'
    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen2.5:7b-instruct"
    assert body["format"] == {"type": "object"}
    assert body["options"]["temperature"] == 0


def test_embed_checks_dimension_and_falls_back_when_route_is_missing() -> None:
    def modern(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    client = _client(modern, embedding_dim=2)
    assert client.embed(["um", "dois"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert client.embed([]) == []

    def legacy(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(404, text="404 page not found")
        body = json.loads(request.content.decode())
        value = 0.5 if body["prompt"] == "um" else 0.6
        return httpx.Response(200, json={"embedding": [value, value]})

    fallback = _client(legacy, embedding_dim=2)
    assert fallback.embed(["um", "dois"]) == [[0.5, 0.5], [0.6, 0.6]]

    mismatch = _client(modern, embedding_dim=3)
    with pytest.raises(OllamaError, match="EMBEDDING_DIM"):
        mismatch.embed(["um", "dois"])


def test_ollama_errors_are_specific() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("recusou")

    with pytest.raises(OllamaConnectionError, match="conectar ao Ollama"):
        _client(refuse).chat([{"role": "user", "content": "oi"}], {})

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("lento")

    with pytest.raises(OllamaTimeoutError, match="não respondeu"):
        _client(slow).embed(["texto"])

    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'qwen' not found"})

    with pytest.raises(OllamaModelError, match="ollama pull"):
        _client(missing).chat([{"role": "user", "content": "oi"}], {})

    def empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "  "}})

    with pytest.raises(OllamaError, match="vazia"):
        _client(empty).chat([{"role": "user", "content": "oi"}], {})


def _client(handler, *, embedding_dim: int = 768) -> OllamaClient:
    settings = Settings(
        _env_file=None,
        ollama_base_url="http://ollama.test",
        ollama_timeout_seconds=30,
        embedding_dim=embedding_dim,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama.test")
    return OllamaClient(settings, client=http)
