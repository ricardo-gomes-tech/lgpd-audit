"""FastAPI: cria a auditoria na hora e executa o checklist em segundo plano."""

from __future__ import annotations

import logging
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError, model_validator
from sqlalchemy.exc import OperationalError

from app import __version__
from app.config import get_settings
from app.db.models import Audit
from app.db.session import database_reachable, session_scope
from app.logging_setup import configure_logging
from app.orchestrator.runner import create_pending_audit, run_audit
from app.reports.render import DISCLAIMER
from app.validation.schemas import format_validation_error

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(get_settings())
    yield


app = FastAPI(
    title="LGPD Audit Agent",
    version=__version__,
    description=DISCLAIMER,
    lifespan=lifespan,
)


class AuditCreate(BaseModel):
    """Corpo JSON. Arquivo entra como multipart no mesmo endpoint."""

    url: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def exactly_one_source(self) -> AuditCreate:
        url = (self.url or "").strip()
        text = (self.text or "").strip()
        if bool(url) == bool(text):
            raise ValueError("Informe exatamente um entre url e text.")
        if url:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("A URL precisa usar http ou https.")
        self.url = url or None
        self.text = text or None
        return self


@dataclass(frozen=True)
class IncomingSource:
    url: str | None = None
    text: str | None = None
    path: str | None = None


@app.get("/health")
def health() -> JSONResponse:
    """Diz se o processo está no ar e se o Postgres responde."""
    database_ok = database_reachable()
    return JSONResponse(
        status_code=200 if database_ok else 503,
        content={
            "status": "ok" if database_ok else "degraded",
            "database": "ok" if database_ok else "unavailable",
        },
    )


@app.post("/audits", status_code=202)
async def create_audit(request: Request, background: BackgroundTasks) -> dict[str, str]:
    """Aceita url, text ou um arquivo e devolve o id antes de terminar a auditoria."""
    source = await _read_source(request)
    try:
        with session_scope() as session:
            audit = create_pending_audit(
                session,
                url=source.url,
                text=source.text,
                path=source.path,
            )
            audit_id = str(audit.id)
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="Banco de dados indisponível.") from exc
    background.add_task(run_audit_job, audit_id)
    logger.info("auditoria aceita", extra={"audit_id": audit_id})
    return {"audit_id": audit_id, "status": "pending"}


@app.get("/audits/{audit_id}")
def get_audit(audit_id: uuid.UUID) -> dict[str, object]:
    """Devolve o estado e, quando houver, o relatório JSON."""
    try:
        with session_scope() as session:
            audit = session.get(Audit, audit_id)
            if audit is None:
                raise HTTPException(status_code=404, detail="Auditoria não encontrada.")
            return _payload(audit)
    except HTTPException:
        raise
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="Banco de dados indisponível.") from exc


def run_audit_job(audit_id: str) -> None:
    """Roda o checklist fora do request. Falha de item já fica gravada pelo runner."""
    configure_logging(get_settings())
    try:
        with session_scope() as session:
            run_audit(session, uuid.UUID(audit_id))
    except Exception:
        logger.exception("falha na auditoria em background", extra={"audit_id": audit_id})


async def _read_source(request: Request) -> IncomingSource:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        return await _read_upload(request)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=422, detail="JSON inválido.") from exc
    try:
        body = AuditCreate.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=format_validation_error(exc)) from exc
    if body.url:
        return IncomingSource(url=body.url)
    text = body.text or ""
    _reject_huge_text(text)
    return IncomingSource(text=text)


async def _read_upload(request: Request) -> IncomingSource:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=422, detail="Envie o arquivo no campo file.")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=422, detail="O arquivo está vazio.")
    filename = Path(getattr(upload, "filename", None) or "documento.txt").name
    suffix = Path(filename).suffix or ".txt"
    handle = tempfile.NamedTemporaryFile(prefix="lgpd-", suffix=suffix, delete=False)
    handle.write(data)
    handle.close()
    return IncomingSource(path=handle.name)


def _reject_huge_text(text: str) -> None:
    limit = get_settings().max_document_chars
    if len(text) > limit:
        raise HTTPException(
            status_code=422,
            detail=f"O texto tem {len(text)} caracteres e o limite é {limit}.",
        )


def _payload(audit: Audit) -> dict[str, object]:
    return {
        "audit_id": str(audit.id),
        "status": audit.status,
        "error": audit.error,
        "source_type": audit.source_type,
        "source_ref": audit.source_ref,
        "chat_model": audit.chat_model,
        "embed_model": audit.embed_model,
        "prompt_version": audit.prompt_version,
        "report": audit.report,
        "created_at": _iso(audit.created_at),
        "finished_at": _iso(audit.finished_at),
    }


def _iso(value: object) -> str | None:
    isoformat = getattr(value, "isoformat", None)
    if not callable(isoformat):
        return None
    rendered = isoformat()
    return rendered if isinstance(rendered, str) else None
