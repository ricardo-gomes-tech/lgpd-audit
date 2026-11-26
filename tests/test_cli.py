"""A CLI exige uma fonte e grava os dois relatórios."""

import uuid
from contextlib import contextmanager

from typer.testing import CliRunner

from app.cli import app
from app.config import get_settings
from app.reports.render import build_report

runner = CliRunner()


def test_run_requires_exactly_one_source() -> None:
    missing = runner.invoke(app, ["run"])
    assert missing.exit_code != 0
    both = runner.invoke(app, ["run", "--url", "https://exemplo.test", "--text", "ola"])
    assert both.exit_code != 0
    absent = runner.invoke(app, ["run", "--file", "nao-existe-politica.txt"])
    assert absent.exit_code == 1
    assert "não encontrado" in absent.stderr.lower() or "não encontrado" in absent.output.lower()


def test_run_writes_json_and_markdown(monkeypatch, tmp_path) -> None:
    report = build_report(
        audit_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        source_type="text",
        source_ref="inline",
        chat_model="qwen2.5:7b-instruct",
        embed_model="nomic-embed-text",
        prompt_version="v1",
        checklist_disclaimer="Não é parecer jurídico.",
        items=[],
        flags=[],
    )

    @contextmanager
    def scope():
        yield object()

    monkeypatch.setattr("app.cli.session_scope", scope)
    monkeypatch.setattr(
        "app.cli.create_pending_audit",
        lambda session, **kwargs: type("Audit", (), {"id": uuid.uuid4()})(),
    )
    monkeypatch.setattr("app.cli.run_audit", lambda session, audit_id, **kwargs: report)
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    get_settings.cache_clear()

    result = runner.invoke(app, ["run", "--text", "Política de teste com texto."])
    get_settings.cache_clear()

    assert result.exit_code == 0, result.output
    assert "Não constitui aconselhamento jurídico" in result.output
    written = list(tmp_path.glob("*.json"))
    assert len(written) == 1
    assert written[0].with_suffix(".md").is_file()
