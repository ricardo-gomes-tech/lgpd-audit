"""As quatro regras cruzadas, com o caso que não deve alertar."""

from app.orchestrator.consistency import ItemView, evaluate_consistency


def _item(
    item_id: str,
    status: str,
    *quotes: str,
    answer: str = "",
) -> ItemView:
    return ItemView(
        item_id=item_id,
        section="secao",
        status=status,
        answer=answer,
        evidence_quotes=quotes,
    )


def _ids(items: list[ItemView]) -> set[str]:
    return {flag.rule_id for flag in evaluate_consistency(items)}


def test_transfer_without_safeguard_is_flagged_from_the_quote_only() -> None:
    items = [
        _item(
            "transfer.international",
            "partial",
            "Os dados de cadastro são transferidos para os Estados Unidos.",
            answer="Há cláusulas-padrão, segundo o modelo.",
        )
    ]
    assert _ids(items) == {"international_transfer_without_safeguard"}


def test_transfer_with_standard_clauses_or_a_denial_is_quiet() -> None:
    protected = [
        _item(
            "transfer.international",
            "compliant",
            "A transferência internacional apoia-se em cláusulas-padrão contratuais.",
        )
    ]
    denied = [
        _item(
            "transfer.international",
            "compliant",
            "Não realizamos transferência internacional de dados.",
        )
    ]
    inconclusive = [
        _item(
            "transfer.international",
            "inconclusive",
            "Os dados são transferidos para o exterior.",
        )
    ]
    assert _ids(protected) == set()
    assert _ids(denied) == set()
    assert _ids(inconclusive) == set()


def test_rights_without_a_channel_are_flagged() -> None:
    flagged = [
        _item("rights.list", "compliant", "O titular pode pedir acesso e correção."),
        _item("rights.exercise", "not_mentioned"),
    ]
    quiet = [
        _item("rights.list", "compliant", "O titular pode pedir acesso."),
        _item("rights.exercise", "partial", "Envie e-mail para privacidade@example."),
    ]
    assert _ids(flagged) == {"rights_without_exercise_channel"}
    assert _ids(quiet) == set()


def test_sharing_without_purpose_is_flagged() -> None:
    flagged = [
        _item("sharing.third_parties", "compliant", "Compartilhamos dados com parceiros."),
        _item("purposes", "not_mentioned"),
    ]
    denied = [
        _item("sharing.third_parties", "compliant", "Não compartilhamos dados com terceiros."),
        _item("purposes", "non_compliant"),
    ]
    with_purpose = [
        _item("sharing.third_parties", "partial", "Compartilhamos dados com operadores."),
        _item("purposes", "compliant", "A finalidade é prestar o serviço."),
    ]
    assert "third_party_sharing_without_purpose" in _ids(flagged)
    assert _ids(denied) == set()
    assert _ids(with_purpose) == set()


def test_children_data_without_guardian_consent_is_flagged() -> None:
    flagged = [
        _item("children.data", "partial", "Coletamos dados de crianças no cadastro escolar.")
    ]
    allowed = [
        _item(
            "children.data",
            "compliant",
            "Coletamos dados de crianças mediante consentimento dos pais.",
        )
    ]
    not_for_minors = [
        _item(
            "children.data",
            "compliant",
            "O serviço não se destina a menores de 18 anos e não coletamos dados de crianças.",
        )
    ]
    assert _ids(flagged) == {"children_data_without_guardian_consent"}
    assert _ids(allowed) == set()
    assert _ids(not_for_minors) == set()
