"""Erros de domínio. A mensagem é o que a CLI e a API mostram ao operador."""


class AuditError(Exception):
    """Falha esperada, com mensagem útil e sem palpite no lugar do resultado."""


class EmptyDocumentError(AuditError):
    """O documento não tinha texto aproveitável."""


class ExtractionError(AuditError):
    """Falha ao obter ou ler o documento de origem."""


class OllamaError(AuditError):
    """Falha genérica na API local do Ollama."""


class OllamaConnectionError(OllamaError):
    """O serviço do Ollama não está acessível."""


class OllamaTimeoutError(OllamaError):
    """Uma chamada ao Ollama estourou o tempo limite."""


class OllamaModelError(OllamaError):
    """O modelo configurado não está disponível no Ollama."""


class OllamaEndpointNotFound(OllamaError):
    """A rota chamada não existe nesta versão do Ollama."""
