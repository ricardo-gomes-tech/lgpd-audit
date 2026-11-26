"""Monta as mensagens do item a partir do template versionado."""

from __future__ import annotations

from pathlib import Path

from app.retrieval.types import RetrievedChunk

PROMPT_VERSION = "v1"
_TEMPLATE_PATH = Path(__file__).with_name("prompts") / "audit_v1.txt"
_TEMPLATE = _TEMPLATE_PATH.read_text(encoding="utf-8")

SYSTEM_MESSAGE = (
    "Você audita a transparência de uma política de privacidade. "
    "Responda apenas com JSON válido, em português, e use somente citações literais "
    "dos trechos fornecidos. Não invente texto e não dê aconselhamento jurídico."
)


def build_messages(
    *,
    item_id: str,
    section: str,
    question: str,
    guidance: str,
    chunks: list[RetrievedChunk],
    validation_error: str | None = None,
) -> list[dict[str, str]]:
    """Mensagens de sistema e de usuário. O erro de validação entra só no retry."""
    retry_block = ""
    if validation_error:
        retry_block = (
            "\nA resposta anterior foi rejeitada pela validação. "
            "Corrija só o que o erro aponta, sem inventar citação.\n"
            f"Erro de validação:\n{validation_error.strip()}\n"
        )
    user = _fill(
        _TEMPLATE,
        {
            "item_id": item_id,
            "section": section,
            "question": question,
            "guidance": guidance.strip(),
            "chunks": _format_chunks(chunks),
            "retry_block": retry_block,
        },
    )
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user},
    ]


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(nenhum trecho recuperado)"
    blocks: list[str] = []
    for chunk in chunks:
        section = chunk.section_title or "sem seção"
        blocks.append(f"[chunk_id={chunk.id} | seção={section}]\n{chunk.content}")
    return "\n\n".join(blocks)


def _fill(template: str, values: dict[str, str]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered
