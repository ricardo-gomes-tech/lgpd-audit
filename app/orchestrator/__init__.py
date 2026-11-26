"""Loop da auditoria: um item por vez, sem framework de agente."""

from app.orchestrator.answer import ItemOutcome, answer_item
from app.orchestrator.consistency import ConsistencyFlag, evaluate_consistency

__all__ = ["ConsistencyFlag", "ItemOutcome", "answer_item", "evaluate_consistency"]
