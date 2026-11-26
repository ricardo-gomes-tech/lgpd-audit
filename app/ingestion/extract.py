"""Lê política a partir de texto, arquivo ou URL."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import httpx
import trafilatura
from pypdf import PdfReader

from app.errors import EmptyDocumentError, ExtractionError
from app.ingestion.clean import clean_text


def extract_text_source(text: str) -> str:
    """Limpa texto já em memória e recusa documento vazio."""
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyDocumentError("O texto informado está vazio.")
    return cleaned


def extract_file(path: Path) -> tuple[str, str]:
    """Devolve o texto e o tipo (`pdf` ou `text`) de um arquivo local."""
    if not path.is_file():
        raise ExtractionError(f"Arquivo não encontrado: {path}")
    if path.suffix.lower() == ".pdf":
        return extract_pdf(path), "pdf"
    return _read_utf8(path), "text"


def extract_pdf(path: Path) -> str:
    """Extrai o texto de um PDF digital. PDF escaneado volta vazio e é recusado."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError(f"Não foi possível ler o PDF {path.name}: {exc}") from exc
    if reader.is_encrypted:
        raise ExtractionError(f"O PDF {path.name} está protegido por senha e não foi lido.")

    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            raise ExtractionError(
                f"Falha ao extrair a página {index} de {path.name}: {exc}"
            ) from exc
    cleaned = clean_text("\n\n".join(pages))
    if not cleaned:
        raise EmptyDocumentError(
            f"O PDF {path.name} não tem texto extraível. PDFs escaneados não são suportados."
        )
    return cleaned


def extract_url(url: str, *, timeout: float) -> str:
    """Baixa uma página e fica com o texto principal, sem menu nem comentário."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ExtractionError("A URL precisa usar http ou https e ter um host.")
    try:
        response = httpx.get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "lgpd-audit/0.1"},
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise ExtractionError(f"Tempo esgotado ao baixar {url}.") from exc
    except httpx.HTTPError as exc:
        raise ExtractionError(f"Falha ao baixar {url}: {exc}") from exc

    extracted = trafilatura.extract(
        response.text,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=True,
    )
    if not extracted:
        raise ExtractionError(f"Nenhum texto principal foi encontrado em {url}.")
    return extract_text_source(extracted)


def _read_utf8(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ExtractionError(f"O arquivo {path.name} não está em UTF-8.") from exc
    except OSError as exc:
        raise ExtractionError(f"Não foi possível ler {path.name}: {exc}") from exc
    return extract_text_source(raw)
