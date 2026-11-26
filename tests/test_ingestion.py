"""Extração, limpeza, chunking por seção e embeddings em lote."""

from pathlib import Path

import httpx
import pytest

from app.errors import EmptyDocumentError, ExtractionError, OllamaError
from app.ingestion.chunk import chunk_embedding_text, chunk_text
from app.ingestion.clean import clean_text
from app.ingestion.embed import embed_in_batches
from app.ingestion.extract import extract_file, extract_text_source, extract_url


def test_clean_text_collapses_whitespace_and_drops_control_chars() -> None:
    raw = "Aurora\r\n\r\n\r\n  controladora\t\t \x00\n\nCNPJ"
    assert clean_text(raw) == "Aurora\n\n controladora\n\nCNPJ".replace(" \n", "\n")


def test_empty_text_is_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text_source("  \n\t ")


def test_text_file_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "politica.txt"
    path.write_text("  A controladora é a Aurora.  \n", encoding="utf-8")
    text, kind = extract_file(path)
    assert kind == "text"
    assert text == "A controladora é a Aurora."

    with pytest.raises(ExtractionError, match="não encontrado"):
        extract_file(tmp_path / "ausente.txt")


def test_non_utf8_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "politica.txt"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ExtractionError, match="UTF-8"):
        extract_file(path)


def test_corrupt_pdf_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "politica.pdf"
    path.write_bytes(b"%PDF-1.4\nisto nao e um pdf")
    with pytest.raises(ExtractionError, match="Não foi possível ler o PDF"):
        extract_file(path)


def test_pdf_with_text_is_extracted(tmp_path: Path) -> None:
    path = tmp_path / "politica.pdf"
    path.write_bytes(_pdf_with_line("Aurora controladora"))
    text, kind = extract_file(path)
    assert kind == "pdf"
    assert "Aurora controladora" in text


def test_blank_pdf_is_empty_document(tmp_path: Path) -> None:
    from pypdf import PdfWriter

    path = tmp_path / "vazio.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(EmptyDocumentError, match="escaneados"):
        extract_file(path)


def test_url_extracts_main_text(monkeypatch: pytest.MonkeyPatch) -> None:
    html = (
        "<html><head><title>Privacidade</title></head><body><article>"
        "<h1>Política</h1><p>A controladora é a Aurora Digital Ltda.</p>"
        "</article></body></html>"
    )

    class Response:
        text = html

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: Response())
    text = extract_url("https://aurora.example/privacidade", timeout=5)
    assert "Aurora Digital" in text


def test_url_rejects_unsupported_scheme() -> None:
    with pytest.raises(ExtractionError, match="http"):
        extract_url("file:///tmp/politica.txt", timeout=5)


def test_url_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*args, **kwargs):
        raise httpx.TimeoutException("lento")

    monkeypatch.setattr(httpx, "get", explode)
    with pytest.raises(ExtractionError, match="Tempo esgotado"):
        extract_url("https://aurora.example/privacidade", timeout=5)


def test_sections_stay_apart_and_chunks_overlap() -> None:
    text = (
        "1. Controlador\n\n"
        "A empresa Aurora é a controladora dos dados.\n\n"
        "2. Dados\n\n"
        "Coletamos nome e e-mail dos clientes.\n"
    )
    chunks = chunk_text(text, chunk_size=400, overlap=40)
    controller = [chunk for chunk in chunks if chunk.section_title == "1. Controlador"]
    data = [chunk for chunk in chunks if chunk.section_title == "2. Dados"]
    assert controller and data
    assert all("Coletamos" not in chunk.content for chunk in controller)
    assert all("controladora" not in chunk.content for chunk in data)
    assert chunk_embedding_text(controller[0]).startswith("1. Controlador")

    paragraph = " ".join(f"palavra{i}" for i in range(80))
    windows = chunk_text(paragraph, chunk_size=80, overlap=30)
    assert len(windows) >= 2
    pairs = zip(windows, windows[1:], strict=False)
    overlaps = [left.content[-20:] in right.content for left, right in pairs]
    assert any(overlaps)


def test_embed_in_batches_preserves_order_and_rejects_short_reply() -> None:
    seen: list[list[str]] = []

    def embed(batch: list[str]) -> list[list[float]]:
        seen.append(batch)
        return [[float(len(text))] for text in batch]

    vectors = embed_in_batches(["aa", "bbb", "c"], embed, batch_size=2)
    assert seen == [["aa", "bbb"], ["c"]]
    assert vectors == [[2.0], [3.0], [1.0]]
    assert embed_in_batches([], embed, batch_size=2) == []

    with pytest.raises(OllamaError):
        embed_in_batches(["aa"], lambda batch: [], batch_size=2)


def _pdf_with_line(line: str) -> bytes:
    stream = f"BT /F1 18 Tf 20 100 Td ({line}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode())
        payload.extend(body)
        payload.extend(b"\nendobj\n")
    xref = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    return bytes(payload)
