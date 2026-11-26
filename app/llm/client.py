"""Chama o Ollama pela API HTTP local. Não há fallback para API externa."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import Settings
from app.errors import (
    OllamaConnectionError,
    OllamaEndpointNotFound,
    OllamaError,
    OllamaModelError,
    OllamaTimeoutError,
)

logger = logging.getLogger(__name__)


class OllamaClient:
    """Cliente síncrono de /api/chat e /api/embed."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=settings.ollama_timeout_seconds,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def chat(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        """Pede uma resposta e devolve o texto cru. O schema vai no parâmetro format."""
        payload = {
            "model": self._settings.ollama_chat_model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "seed": self._settings.ollama_seed},
        }
        data = self._post("/api/chat", payload, self._settings.ollama_chat_model)
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise OllamaError("A resposta do Ollama não trouxe message.content.") from exc
        if not isinstance(content, str) or not content.strip():
            raise OllamaError("O Ollama devolveu uma resposta vazia.")
        return content

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embute um lote. Se /api/embed não existir, usa /api/embeddings texto a texto."""
        if not texts:
            return []
        payload = {"model": self._settings.ollama_embed_model, "input": texts}
        try:
            data = self._post("/api/embed", payload, self._settings.ollama_embed_model)
        except OllamaEndpointNotFound:
            return self._embed_legacy(texts)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise OllamaError("A resposta de embedding do Ollama não trouxe a lista embeddings.")
        vectors = _as_vectors(embeddings)
        if len(vectors) != len(texts):
            raise OllamaError(
                f"O Ollama devolveu {len(vectors)} embeddings para {len(texts)} textos."
            )
        self._check_dim(vectors)
        return vectors

    def _embed_legacy(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            data = self._post(
                "/api/embeddings",
                {"model": self._settings.ollama_embed_model, "prompt": text},
                self._settings.ollama_embed_model,
            )
            embedding = data.get("embedding")
            if not isinstance(embedding, list):
                raise OllamaError("A resposta legada de embedding não trouxe o vetor.")
            vectors.append(_as_float_vector(embedding))
        self._check_dim(vectors)
        return vectors

    def _check_dim(self, vectors: list[list[float]]) -> None:
        expected = self._settings.embedding_dim
        for vector in vectors:
            if len(vector) != expected:
                raise OllamaError(
                    f"O modelo {self._settings.ollama_embed_model} gerou vetores de dimensão "
                    f"{len(vector)}, mas EMBEDDING_DIM está em {expected}."
                )

    def _post(self, path: str, payload: dict[str, Any], model: str) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Não foi possível conectar ao Ollama em {self._settings.ollama_base_url}. "
                "Verifique se o serviço está em execução."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama não respondeu em {self._settings.ollama_timeout_seconds:.0f}s "
                f"({path}, modelo {model})."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Erro de rede ao chamar o Ollama: {exc}") from exc

        if response.status_code >= 400:
            detail = response.text[:500]
            if response.status_code == 404 and _model_missing(detail):
                raise OllamaModelError(
                    f"Modelo {model} não encontrado no Ollama. Execute: ollama pull {model}"
                )
            if response.status_code == 404:
                raise OllamaEndpointNotFound(
                    f"O endpoint {path} não existe neste Ollama ({detail or '404'})."
                )
            raise OllamaError(f"Ollama retornou HTTP {response.status_code} em {path}: {detail}")

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError("O Ollama retornou um corpo que não é JSON.") from exc
        if not isinstance(data, dict):
            raise OllamaError("O Ollama retornou um JSON que não é um objeto.")
        logger.info("ollama call ok path=%s model=%s", path, model)
        return data


def _model_missing(detail: str) -> bool:
    lowered = detail.casefold()
    return "model" in lowered and "not found" in lowered


def _as_vectors(raw: list[Any]) -> list[list[float]]:
    return [_as_float_vector(item) for item in raw]


def _as_float_vector(raw: Any) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise OllamaError("Um embedding veio vazio ou fora do formato de lista.")
    try:
        return [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise OllamaError("Um embedding continha valor que não é número.") from exc
