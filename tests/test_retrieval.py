"""RRF, texto das consultas e o SQL das duas pernas da busca."""

import uuid

from sqlalchemy.dialects import postgresql

from app.config import Settings
from app.retrieval.query import keyword_query_text, vector_query_text
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.search import _keyword_stmt, _vector_stmt, hybrid_search
from app.retrieval.types import RetrievedChunk


def test_rrf_promotes_the_chunk_found_by_both_legs() -> None:
    fused = reciprocal_rank_fusion(
        [["x", "y", "z"], ["y", "w"]],
        k=60,
        top_n=4,
    )
    assert [item for item, _score in fused] == ["y", "x", "w", "z"]
    scores = dict(fused)
    assert scores["y"] == (1 / 62) + (1 / 61)


def test_rrf_keeps_a_single_ranking_in_order_and_drops_duplicates() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "a", "c"]], k=60, top_n=3)
    assert [item for item, _score in fused] == ["a", "b", "c"]
    assert fused[0][1] == 1 / 61


def test_rrf_empty_rankings_return_nothing() -> None:
    assert reciprocal_rank_fusion([[], []], k=60, top_n=5) == []


def test_query_text_splits_vector_phrase_from_keyword_or() -> None:
    question = "A política identifica o controlador?"
    hints = ["controlador", "razão social", "  "]
    assert vector_query_text(question, hints) == f"{question} controlador razão social"
    assert keyword_query_text(question, hints) == 'controlador OR "razão social"'
    assert keyword_query_text(question, []) == question


def test_search_sql_uses_cosine_distance_and_portuguese_tsquery() -> None:
    document_id = uuid.uuid4()
    dialect = postgresql.dialect()
    vector_sql = str(
        _vector_stmt(document_id, [0.1, 0.2], 5).compile(
            dialect=dialect,
            compile_kwargs={"literal_binds": True},
        )
    )
    keyword = _keyword_stmt(document_id, "controlador", 5).compile(dialect=dialect)
    keyword_sql = str(keyword)
    assert "<=>" in vector_sql
    assert "websearch_to_tsquery" in keyword_sql
    assert "portuguese" in keyword.params.values()
    assert "controlador" in keyword.params.values()
    assert "ts_rank_cd" in keyword_sql
    assert "@@" in keyword_sql


def test_hybrid_search_returns_fused_order() -> None:
    class Row:
        def __init__(self, chunk_id: int, content: str) -> None:
            self.id = chunk_id
            self.section_title = None
            self.content = content

    rows = [Row(1, "um"), Row(2, "dois"), Row(3, "tres")]
    session = _ScriptedSession([[1, 2], [2, 3], rows])
    found = hybrid_search(
        session,  # type: ignore[arg-type]
        document_id=uuid.uuid4(),
        question="Quem é o controlador?",
        hints=["controlador"],
        query_embedding=[0.0, 1.0],
        settings=Settings(
            _env_file=None,
            retrieval_top_k=3,
            retrieval_candidate_k=5,
            rrf_k=60,
        ),
    )
    assert [chunk.id for chunk in found] == [2, 1, 3]
    assert all(isinstance(chunk, RetrievedChunk) for chunk in found)
    assert found[0].content == "dois"


class _ScriptedSession:
    def __init__(self, script: list) -> None:
        self._pending = list(script)

    def scalars(self, statement):
        return _Rows(self._pending.pop(0))


class _Rows:
    def __init__(self, rows: list) -> None:
        self._rows = rows

    def all(self) -> list:
        return self._rows
