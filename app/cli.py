"""CLI: lgpd-audit run --url | --file | --text."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from app.config import get_settings
from app.db.session import session_scope
from app.errors import AuditError, EmptyDocumentError, ExtractionError, OllamaError
from app.logging_setup import configure_logging
from app.orchestrator.runner import create_pending_audit, run_audit
from app.reports.render import render_markdown, write_reports

app = typer.Typer(
    add_completion=False,
    help="Audita uma política de privacidade contra o checklist de transparência da LGPD.",
)


@app.callback()
def cli() -> None:
    """Comandos da auditoria. O fluxo principal é `run`."""


@app.command("run")
def run_command(
    url: Annotated[str | None, typer.Option("--url", help="URL da política.")] = None,
    file: Annotated[Path | None, typer.Option("--file", help="PDF ou texto UTF-8.")] = None,
    text: Annotated[str | None, typer.Option("--text", help="Política já em texto.")] = None,
) -> None:
    """Lê a política, roda o checklist e grava o relatório em JSON e Markdown."""
    chosen = [source is not None for source in (url, file, text)]
    if sum(chosen) != 1:
        raise typer.BadParameter("Informe exatamente uma fonte: --url, --file ou --text.")
    if file is not None and not file.is_file():
        _fail(f"Arquivo não encontrado: {file}")

    settings = get_settings()
    configure_logging(settings)
    try:
        with session_scope() as session:
            audit = create_pending_audit(
                session,
                url=url,
                text=text,
                path=str(file) if file is not None else None,
            )
            report = run_audit(session, audit.id, settings=settings)
    except (AuditError, EmptyDocumentError, ExtractionError, OllamaError, LookupError) as exc:
        _fail(str(exc))

    markdown = render_markdown(report)
    json_path, markdown_path = write_reports(Path(settings.reports_dir), report, markdown)
    typer.echo(f"Relatório JSON: {json_path}")
    typer.echo(f"Relatório Markdown: {markdown_path}")
    typer.echo(markdown)


def _fail(message: str) -> None:
    typer.secho(message, err=True, fg=typer.colors.RED)
    raise typer.Exit(code=1)
