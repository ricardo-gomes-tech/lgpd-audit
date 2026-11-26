"""Health, validação do POST e consulta sem depender do Postgres."""

import uuid
from contextlib import contextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.main import app


def test_health_reports_database_state(monkeypatch) -> None:
    monkeypatch.setattr("app.api.main.database_reachable", lambda: True)
    client = TestClient(app)
    ok = client.get("/health")
    assert ok.status_code == 200
    assert ok.json() == {"status": "ok", "database": "ok"}

    monkeypatch.setattr("app.api.main.database_reachable", lambda: False)
    degraded = client.get("/health")
    assert degraded.status_code == 503
    assert degraded.json()["database"] == "unavailable"


def test_post_requires_exactly_one_source() -> None:
    client = TestClient(app)
    empty = client.post("/audits", json={})
    assert empty.status_code == 422
    both = client.post("/audits", json={"url": "https://exemplo.test/p", "text": "texto"})
    assert both.status_code == 422
    bad_scheme = client.post("/audits", json={"url": "file:///tmp/politica.txt"})
    assert bad_scheme.status_code == 422
    invalid = client.post("/audits", content="{", headers={"Content-Type": "application/json"})
    assert invalid.status_code == 422


def test_post_accepts_text_and_get_returns_404_for_unknown_id(monkeypatch) -> None:
    created = SimpleNamespace(id=uuid.uuid4())
    jobs: list[str] = []

    @contextmanager
    def scope():
        yield object()

    monkeypatch.setattr("app.api.main.session_scope", scope)
    monkeypatch.setattr("app.api.main.create_pending_audit", lambda session, **kwargs: created)
    monkeypatch.setattr("app.api.main.run_audit_job", lambda audit_id: jobs.append(audit_id))

    client = TestClient(app)
    response = client.post("/audits", json={"text": "Política de privacidade de teste."})
    assert response.status_code == 202
    body = response.json()
    assert body == {"audit_id": str(created.id), "status": "pending"}
    assert jobs == [str(created.id)]

    class Missing:
        def get(self, model, ident):
            return None

    @contextmanager
    def missing_scope():
        yield Missing()

    monkeypatch.setattr("app.api.main.session_scope", missing_scope)
    unknown = client.get(f"/audits/{uuid.uuid4()}")
    assert unknown.status_code == 404


def test_upload_requires_a_file() -> None:
    client = TestClient(app)
    response = client.post("/audits", files={"note": ("a.txt", b"oi", "text/plain")})
    assert response.status_code == 422
