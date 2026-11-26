"""O id da auditoria entra em toda linha emitida durante o fluxo."""

import json
import logging

from app.config import Settings
from app.logging_setup import AuditFilter, JsonFormatter, audit_id_var, configure_logging


def test_json_log_includes_audit_id() -> None:
    token = audit_id_var.set("audit-123")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="item iniciado",
            args=(),
            exc_info=None,
        )
        assert AuditFilter().filter(record) is True
        payload = json.loads(JsonFormatter().format(record))
    finally:
        audit_id_var.reset(token)

    assert payload["message"] == "item iniciado"
    assert payload["audit_id"] == "audit-123"
    assert payload["level"] == "INFO"
    assert "\n" not in JsonFormatter().format(record)


def test_json_log_stays_on_one_line_when_the_message_has_breaks() -> None:
    record = logging.LogRecord(
        name="app.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="falha\nna segunda linha",
        args=(),
        exc_info=None,
    )
    rendered = JsonFormatter().format(record)
    assert "\n" not in rendered
    assert json.loads(rendered)["message"] == "falha na segunda linha"


def test_configure_logging_is_idempotent() -> None:
    settings = Settings(_env_file=None, log_level="INFO")
    configure_logging(settings)
    handlers_before = len(logging.getLogger().handlers)
    configure_logging(settings)
    assert len(logging.getLogger().handlers) == handlers_before
