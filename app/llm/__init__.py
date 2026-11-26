"""Cliente HTTP do Ollama e prompts versionados."""

from app.llm.client import OllamaClient
from app.llm.prompts import PROMPT_VERSION, build_messages

__all__ = ["PROMPT_VERSION", "OllamaClient", "build_messages"]
