"""Regras determinísticas entre respostas. O modelo não participa desta etapa.

A busca de termos remove acento e hífen só aqui, para a regra não depender
da grafia. A checagem de evidência do item continua sensível a acento.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_SPACES = re.compile(r"\s+")

_TRANSFER_HAPPENS = (
    "transferid",
    "transferencia",
    "outros paises",
    "fora do brasil",
    "no exterior",
    "para o exterior",
)
_NO_TRANSFER = (
    "nao realiza transferencia",
    "nao realizamos transferencia",
    "nao transferimos",
    "nao transfere",
    "nao ha transferencia",
    "sem transferencia internacional",
)
_SAFEGUARDS = (
    "clausulas padrao",
    "clausulas contratuais padrao",
    "normas corporativas globais",
    "normas corporativas vinculantes",
    "binding corporate rules",
    "decisao de adequacao",
    "nivel adequado de protecao",
    "consentimento especifico",
)
_SHARING_HAPPENS = ("compartilh", "terceiros", "operadores", "fornecedores", "parceiros")
_NO_SHARING = (
    "nao compartilhamos",
    "nao ha compartilhamento",
    "sem compartilhamento",
    "nao compartilham",
)
_CHILDREN_COLLECT = (
    "dados de criancas",
    "dados de adolescentes",
    "menores de 18",
    "menores de idade",
)
_CHILDREN_DENY = (
    "nao se destina a menores",
    "nao coletamos",
    "nao e dirigido",
    "nao direcionado a criancas",
    "vedado a menores",
)
_GUARDIAN = (
    "dos pais",
    "do responsavel",
    "dos responsaveis",
    "responsavel legal",
)


@dataclass(frozen=True)
class ItemView:
    """Recorte de um item já validado, o bastante para as regras cruzadas."""

    item_id: str
    section: str
    status: str
    answer: str
    evidence_quotes: tuple[str, ...]


@dataclass(frozen=True)
class ConsistencyFlag:
    """Alerta produzido por código, com os itens que o sustentam."""

    rule_id: str
    message: str
    item_ids: tuple[str, ...]


def evaluate_consistency(items: list[ItemView]) -> list[ConsistencyFlag]:
    """Aplica as regras na ordem fixa. Item inconclusivo não dispara regra."""
    by_id = {item.item_id: item for item in items}
    flags: list[ConsistencyFlag] = []
    rules = (
        _transfer_without_safeguard,
        _rights_without_channel,
        _sharing_without_purpose,
        _children_without_guardian,
    )
    for rule in rules:
        flag = rule(by_id)
        if flag is not None:
            flags.append(flag)
    return flags


def _transfer_without_safeguard(items: dict[str, ItemView]) -> ConsistencyFlag | None:
    item = items.get("transfer.international")
    if item is None or item.status not in {"compliant", "partial"}:
        return None
    quotes = _quotes(item)
    if _has(quotes, _NO_TRANSFER):
        return None
    if _has(quotes, _TRANSFER_HAPPENS) and not _has(quotes, _SAFEGUARDS):
        return ConsistencyFlag(
            rule_id="international_transfer_without_safeguard",
            message=(
                "A política indica transferência internacional de dados e não descreve "
                "salvaguarda, como cláusulas-padrão, normas corporativas ou decisão de adequação."
            ),
            item_ids=("transfer.international",),
        )
    return None


def _rights_without_channel(items: dict[str, ItemView]) -> ConsistencyFlag | None:
    listed = items.get("rights.list")
    exercise = items.get("rights.exercise")
    if listed is None or exercise is None:
        return None
    if listed.status in {"compliant", "partial"} and exercise.status in {
        "non_compliant",
        "not_mentioned",
    }:
        return ConsistencyFlag(
            rule_id="rights_without_exercise_channel",
            message="A política apresenta direitos dos titulares, mas não explica como exercê-los.",
            item_ids=("rights.list", "rights.exercise"),
        )
    return None


def _sharing_without_purpose(items: dict[str, ItemView]) -> ConsistencyFlag | None:
    sharing = items.get("sharing.third_parties")
    purposes = items.get("purposes")
    if sharing is None or purposes is None:
        return None
    if sharing.status not in {"compliant", "partial"}:
        return None
    if purposes.status not in {"non_compliant", "not_mentioned"}:
        return None
    quotes = _quotes(sharing)
    if _has(quotes, _NO_SHARING) or not _has(quotes, _SHARING_HAPPENS):
        return None
    return ConsistencyFlag(
        rule_id="third_party_sharing_without_purpose",
        message=(
            "A política indica compartilhamento com terceiros "
            "e não informa a finalidade do tratamento."
        ),
        item_ids=("sharing.third_parties", "purposes"),
    )


def _children_without_guardian(items: dict[str, ItemView]) -> ConsistencyFlag | None:
    item = items.get("children.data")
    if item is None or item.status not in {"compliant", "partial"}:
        return None
    quotes = _quotes(item)
    if _has(quotes, _CHILDREN_DENY) or not _has(quotes, _CHILDREN_COLLECT):
        return None
    if _has(quotes, _GUARDIAN):
        return None
    return ConsistencyFlag(
        rule_id="children_data_without_guardian_consent",
        message=(
            "A política indica tratamento de dados de crianças ou adolescentes "
            "e não menciona consentimento de pai, mãe ou responsável."
        ),
        item_ids=("children.data",),
    )


def _quotes(item: ItemView) -> str:
    return " ".join(item.evidence_quotes)


def _has(text: str, terms: tuple[str, ...]) -> bool:
    folded = _fold(text)
    return any(_fold(term) in folded for term in terms)


def _fold(value: str) -> str:
    without_hyphen = value.replace("-", " ")
    decomposed = unicodedata.normalize("NFKD", without_hyphen.casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return _SPACES.sub(" ", plain).strip()
