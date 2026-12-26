import pytest

from app.data import eval_cases, rows_to_documents
from app.retrieval import reciprocal_rank_fusion
from scripts.evaluate import metrics


def test_rows_skip_empty_and_duplicate_support():
    rows = [{"support": ""}, {"support": "A  fact."}, {"support": "A fact."},
            {"support": None}, {"support": "B fact."}, {"support": "C fact."}]
    docs = rows_to_documents(rows, limit=2)
    assert [(d.id, d.text) for d in docs] == [(0, "A fact."), (1, "B fact.")]


def test_eval_cases_only_use_indexed_passages():
    docs = {d.id: d for d in rows_to_documents([{"support": "A fact."}], 5)}
    rows = [{"support": "Other", "question": "q1", "correct_answer": "x"},
            {"support": "A  fact.", "question": "q2", "correct_answer": "y"}]
    assert eval_cases(rows, docs, 5) == [{"question": "q2", "answer": "y", "doc_id": 0}]


def test_metrics():
    assert metrics([[1, 2], [2, 1], [3]], [1, 1, 1]) == {"hit@4": 0.667, "mrr": 0.5}


def test_fusion_prefers_ids_found_by_both_searches():
    assert reciprocal_rank_fusion([[1, 2], [3, 2]])[0][0] == 2


def test_keyword_search_ignores_unrelated_documents(retriever):
    assert retriever.keyword_ranking("What is the Coriolis effect?", 5) == [2]
    assert retriever.keyword_ranking("the of and", 5) == []


def test_hybrid_search_returns_best_match(retriever):
    hits = retriever.search("how do mitochondria release energy", [0.0, 1.0, 0.0], 2)
    assert hits[0].id == 1
    assert len(hits) == 2


def test_index_rejects_mismatched_input(retriever):
    with pytest.raises(ValueError):
        retriever.index([], [])
