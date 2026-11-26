"""Divide o texto por seção e, dentro dela, em janelas com sobreposição.

Uma seção não se mistura com a seguinte. A sobreposição só acontece entre
janelas da mesma seção, para a busca não perder a frase que cai na fronteira.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+\S.{0,120}$")
_ALL_CAPS_HEADING = re.compile(r"^[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9][A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9 \-–—/]{5,80}$")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """Trecho ainda sem embedding, na ordem do documento."""

    index: int
    section_title: str | None
    content: str


def chunk_text(text: str, *, chunk_size: int, overlap: int) -> list[TextChunk]:
    """Quebra `text` em trechos de até `chunk_size` caracteres, com `overlap`."""
    if chunk_size < 1:
        raise ValueError("chunk_size deve ser positivo.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap deve ser menor que chunk_size.")

    drafts: list[tuple[str | None, str]] = []
    for title, body in _split_sections(text):
        for part in _pack(body, chunk_size, overlap):
            if part:
                drafts.append((title, part))
    return [
        TextChunk(index=index, section_title=title, content=content)
        for index, (title, content) in enumerate(drafts)
    ]


def chunk_embedding_text(chunk: TextChunk) -> str:
    """Texto enviado ao modelo de embedding. O título entra só no vetor, não na citação."""
    if chunk.section_title:
        return f"{chunk.section_title}\n\n{chunk.content}"
    return chunk.content


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.split("\n"):
        title = _heading_title(line.strip())
        if title:
            sections.append((title, []))
            continue
        sections[-1][1].append(line)

    result = [(title, "\n".join(lines).strip()) for title, lines in sections]
    result = [(title, body) for title, body in result if body]
    if result:
        return result
    stripped = text.strip()
    return [(None, stripped)] if stripped else []


def _heading_title(stripped: str) -> str | None:
    if not stripped or len(stripped) > 100:
        return None
    markdown = _MARKDOWN_HEADING.match(stripped)
    if markdown:
        return markdown.group(1).strip()
    if _NUMBERED_HEADING.match(stripped) and len(stripped) <= 90:
        return stripped
    if _ALL_CAPS_HEADING.match(stripped):
        return stripped
    return None


def _pack(body: str, size: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    if not paragraphs:
        return []
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        pieces = [paragraph] if len(paragraph) <= size else _split_long(paragraph, size, overlap)
        for piece in pieces:
            candidate = piece if not current else f"{current}\n\n{piece}"
            if len(candidate) <= size:
                current = candidate
                continue
            if current:
                chunks.append(current.strip())
                current = _with_overlap(current, piece, overlap)
            else:
                current = piece
            if len(current) > size:
                chunks.append(piece.strip())
                current = _overlap_tail(piece, overlap)
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _split_long(paragraph: str, size: int, overlap: int) -> list[str]:
    sentences = [part.strip() for part in _SENTENCE_BREAK.split(paragraph) if part.strip()]
    if len(sentences) <= 1:
        return _slide(paragraph, size, overlap)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > size:
            if current:
                parts.append(current.strip())
                current = ""
            parts.extend(_slide(sentence, size, overlap))
            continue
        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                parts.append(current.strip())
            current = sentence
    if current.strip():
        parts.append(current.strip())
    return parts


def _slide(text: str, size: int, overlap: int) -> list[str]:
    step = max(1, size - overlap)
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start += step
    return parts


def _with_overlap(previous: str, piece: str, overlap: int) -> str:
    tail = _overlap_tail(previous, overlap)
    if not tail:
        return piece
    return f"{tail}\n\n{piece}".strip()


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    if 0 < space < len(tail) - 1:
        tail = tail[space + 1 :]
    return tail.strip()
