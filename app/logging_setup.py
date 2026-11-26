"""Logs em JSON. Cada linha carrega o id da auditoria quando há uma em andamento."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from app.config import Settings

audit_id_var: ContextVar[str | None] = ContextVar("audit_id", default=None)

_CONFIGURED = False
_EXTRA_KEYS = ("item_id", "attempt", "audit_id")


class AuditFilter(logging.Filter):
    """Copia o id da auditoria do contexto para o registro de log."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "audit_id", None) is None:
            record.audit_id = audit_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """Uma linha JSON por evento."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage().replace("\n", " "),
            "audit_id": getattr(record, "audit_id", None),
        }
        for key in _EXTRA_KEYS:
            if key == "audit_id":
                continue
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info).replace("\n", "\\n")
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(settings: Settings) -> None:
    """Instala o formatter JSON uma vez no logger raiz."""
    global _CONFIGURED
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    if _CONFIGURED:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(AuditFilter())
    root.addHandler(handler)
    _CONFIGURED = True
