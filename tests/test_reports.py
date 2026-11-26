"""Pontuação, aviso jurídico e os dois formatos do relatório."""

from app.reports.render import DISCLAIMER, build_report, render_markdown, write_reports


def test_score_excludes_inconclusive_and_counts_silence_as_zero() -> None:
    report = build_report(
        audit_id="audit-1",
        document_id="doc-1",
        source_type="text",
        source_ref="inline",
        chat_model="qwen2.5:7b-instruct",
        embed_model="nomic-embed-text",
        prompt_version="v1",
        checklist_disclaimer="Não é um parecer jurídico.",
        items=[
            _item("controller.identification", "controlador", "compliant"),
            _item("data.collected", "dados", "partial", quote="Coletamos nome e e-mail."),
            _item("purposes", "finalidades", "non_compliant"),
            _item("rights.list", "direitos", "not_mentioned"),
            _item("cookies", "cookies", "inconclusive", confidence=None),
        ],
        flags=[
            {
                "rule_id": "rights_without_exercise_channel",
                "message": "Direitos sem canal.",
                "item_ids": ["rights.list", "rights.exercise"],
            }
        ],
    )
    assert report.score == 0.375
    assert report.disclaimer == DISCLAIMER
    assert report.counts["inconclusive"] == 1
    assert report.counts["not_mentioned"] == 1
    by_section = {section.section: section for section in report.section_scores}
    assert by_section["controlador"].score == 1
    assert by_section["dados"].score == 0.5
    assert by_section["cookies"].score is None
    assert report.findings[1].evidence[0].quote == "Coletamos nome e e-mail."
    assert report.findings[0].trace.prompt_text == "prompt usado"

    markdown = render_markdown(report)
    assert "Não constitui aconselhamento jurídico" in markdown
    assert "37.5%" in markdown
    assert "Coletamos nome e e-mail." in markdown
    assert "rights_without_exercise_channel" in markdown
    assert "n/d" in markdown


def test_only_inconclusive_items_have_no_score(tmp_path) -> None:
    report = build_report(
        audit_id="audit-2",
        document_id="doc-2",
        source_type="text",
        source_ref="inline",
        chat_model="qwen",
        embed_model="nomic",
        prompt_version="v1",
        checklist_disclaimer="Aviso.",
        items=[_item("cookies", "cookies", "inconclusive", confidence=None)],
        flags=[],
    )
    assert report.score is None
    markdown = render_markdown(report)
    assert "Nenhum alerta de consistência." in markdown
    json_path, markdown_path = write_reports(tmp_path, report, markdown)
    saved = json_path.read_text(encoding="utf-8")
    assert "Não constitui aconselhamento jurídico" in saved
    assert "prompt usado" in saved
    assert markdown_path.read_text(encoding="utf-8") == markdown


def _item(
    item_id: str,
    section: str,
    status: str,
    *,
    quote: str | None = None,
    confidence: str | None = "medium",
) -> dict:
    evidence = []
    if quote:
        evidence.append({"chunk_id": 3, "quote": quote})
    return {
        "item_id": item_id,
        "section": section,
        "question": "A política trata deste ponto?",
        "status": status,
        "confidence": confidence,
        "answer": "Resposta curta do item.",
        "evidence": evidence,
        "attempts": 2,
        "latency_ms": 40,
        "prompt_text": "prompt usado",
        "retrieved_chunks": [{"id": 3, "content": quote or "", "score": 0.2}],
        "validation_errors": [],
        "attempt_log": [{"attempt": 1, "error": "erro", "latency_ms": 10}],
    }
