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


def test_configure_logging_is_idempotent() -> None:
    settings = Settings(_env_file=None, log_level="INFO")
    configure_logging(settings)
    handlers_before = len(logging.getLogger().handlers)
    configure_logging(settings)
    assert len(logging.getLogger().handlers) == handlers_before
