"""Monta a pontuação e os dois formatos do relatório.

Pontuação = média dos itens com resposta concluída.
atendido = 1, parcial = 0,5, não atendido ou não mencionado = 0.
Item inconclusivo fica de fora: é falha do agente, não da política.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DISCLAIMER = (
    "Este relatório é uma verificação automatizada de transparência e boas práticas "
    "com base em um checklist. Não constitui aconselhamento jurídico nem substitui "
    "a análise de um profissional do Direito."
)
SCORE_NOTE = (
    "Pontuação = média dos itens concluídos: atendido = 1, parcial = 0,5, "
    "não atendido ou não mencionado = 0. Itens inconclusivos ficam de fora."
)

_WEIGHTS = {
    "compliant": 1.0,
    "partial": 0.5,
    "non_compliant": 0.0,
    "not_mentioned": 0.0,
}
_COUNTED = ("compliant", "partial", "non_compliant", "not_mentioned", "inconclusive")
_LABELS = {
    "compliant": "Atendido",
    "partial": "Parcial",
    "non_compliant": "Não atendido",
    "not_mentioned": "Não mencionado",
    "inconclusive": "Inconclusivo",
}


class ReportEvidence(BaseModel):
    chunk_id: int
    quote: str


class FindingTrace(BaseModel):
    prompt_text: str
    retrieved_chunks: list[dict[str, Any]]
    validation_errors: list[str]
    attempt_log: list[dict[str, Any]]


class Finding(BaseModel):
    item_id: str
    section: str
    question: str
    status: str
    confidence: str | None
    answer: str
    evidence: list[ReportEvidence]
    attempts: int
    latency_ms: int
    trace: FindingTrace


class SectionScore(BaseModel):
    section: str
    score: float | None
    compliant: int = 0
    partial: int = 0
    non_compliant: int = 0
    not_mentioned: int = 0
    inconclusive: int = 0


class ReportFlag(BaseModel):
    rule_id: str
    message: str
    item_ids: list[str]


class AuditReport(BaseModel):
    """Relatório persistido no banco e gravado em arquivo pela CLI."""

    audit_id: str
    disclaimer: str
    score_note: str
    checklist_disclaimer: str
    document_id: str
    source_type: str
    source_ref: str
    chat_model: str
    embed_model: str
    prompt_version: str
    score: float | None
    counts: dict[str, int]
    section_scores: list[SectionScore]
    flags: list[ReportFlag]
    findings: list[Finding] = Field(default_factory=list)


def build_report(
    *,
    audit_id: str,
    document_id: str,
    source_type: str,
    source_ref: str,
    chat_model: str,
    embed_model: str,
    prompt_version: str,
    checklist_disclaimer: str,
    items: list[dict[str, Any]],
    flags: list[dict[str, Any]],
) -> AuditReport:
    """Agrega os itens já validados. Não chama modelo."""
    findings = [_finding(item) for item in items]
    return AuditReport(
        audit_id=audit_id,
        disclaimer=DISCLAIMER,
        score_note=SCORE_NOTE,
        checklist_disclaimer=checklist_disclaimer.strip(),
        document_id=document_id,
        source_type=source_type,
        source_ref=source_ref,
        chat_model=chat_model,
        embed_model=embed_model,
        prompt_version=prompt_version,
        score=_score(findings),
        counts=_counts(findings),
        section_scores=_sections(findings),
        flags=[ReportFlag.model_validate(flag) for flag in flags],
        findings=findings,
    )


def render_markdown(report: AuditReport) -> str:
    """Versão legível. O rastro completo fica no JSON."""
    lines = [
        "# Relatório de auditoria LGPD",
        "",
        f"> **Aviso:** {report.disclaimer}",
        "",
        f"- Documento: `{report.source_ref}` ({report.source_type})",
        f"- Modelo de chat: `{report.chat_model}`",
        f"- Modelo de embedding: `{report.embed_model}`",
        f"- Prompt: `{report.prompt_version}`",
        f"- Pontuação geral: {_percent(report.score)}",
        "",
        report.score_note,
        "",
        "## Pontuação por seção",
        "",
        "| Seção | Pontuação | Atendidos | Parciais | Não atendidos | "
        "Não mencionados | Inconclusivos |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for section in report.section_scores:
        lines.append(
            f"| {section.section} | {_percent(section.score)} | {section.compliant} | "
            f"{section.partial} | {section.non_compliant} | {section.not_mentioned} | "
            f"{section.inconclusive} |"
        )
    lines.extend(["", "## Achados", ""])
    for finding in report.findings:
        label = _LABELS.get(finding.status, finding.status)
        lines.append(f"### {finding.item_id} — {label}")
        lines.append("")
        lines.append(finding.question)
        lines.append("")
        lines.append(finding.answer)
        lines.append("")
        if finding.evidence:
            lines.append("Evidência:")
            lines.append("")
            for quote in finding.evidence:
                lines.append(f"> {quote.quote}")
                lines.append(">")
                lines.append(f"> chunk {quote.chunk_id}")
                lines.append("")
        else:
            lines.append("Sem citação.")
            lines.append("")
    lines.extend(["## Alertas de consistência", ""])
    if report.flags:
        for flag in report.flags:
            joined = ", ".join(flag.item_ids)
            lines.append(f"- **{flag.rule_id}** ({joined}): {flag.message}")
    else:
        lines.append("Nenhum alerta de consistência.")
    lines.extend(
        [
            "",
            "## Rastro",
            "",
            "O JSON guarda, em cada item, o prompt, os trechos recuperados, "
            "as tentativas, os erros de validação e a latência.",
            "",
            f"> {report.disclaimer}",
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(directory: Path, report: AuditReport, markdown: str) -> tuple[Path, Path]:
    """Grava `reports/{audit_id}.json` e `.md`."""
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{report.audit_id}.json"
    markdown_path = directory / f"{report.audit_id}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    return json_path, markdown_path


def _finding(item: dict[str, Any]) -> Finding:
    evidence = [ReportEvidence.model_validate(quote) for quote in item.get("evidence", [])]
    trace = FindingTrace(
        prompt_text=item.get("prompt_text", ""),
        retrieved_chunks=list(item.get("retrieved_chunks", [])),
        validation_errors=list(item.get("validation_errors", [])),
        attempt_log=list(item.get("attempt_log", [])),
    )
    return Finding(
        item_id=item["item_id"],
        section=item["section"],
        question=item["question"],
        status=item["status"],
        confidence=item.get("confidence"),
        answer=item["answer"],
        evidence=evidence,
        attempts=int(item["attempts"]),
        latency_ms=int(item["latency_ms"]),
        trace=trace,
    )


def _score(findings: list[Finding]) -> float | None:
    scored = [finding for finding in findings if finding.status in _WEIGHTS]
    if not scored:
        return None
    total = sum(_WEIGHTS[finding.status] for finding in scored)
    return total / len(scored)


def _counts(findings: list[Finding]) -> dict[str, int]:
    return {status: sum(finding.status == status for finding in findings) for status in _COUNTED}


def _sections(findings: list[Finding]) -> list[SectionScore]:
    order: list[str] = []
    grouped: dict[str, list[Finding]] = {}
    for finding in findings:
        if finding.section not in grouped:
            order.append(finding.section)
            grouped[finding.section] = []
        grouped[finding.section].append(finding)
    sections: list[SectionScore] = []
    for name in order:
        group = grouped[name]
        counts = _counts(group)
        sections.append(SectionScore(section=name, score=_score(group), **counts))
    return sections


def _percent(score: float | None) -> str:
    if score is None:
        return "n/d"
    return f"{score * 100:.1f}%"
