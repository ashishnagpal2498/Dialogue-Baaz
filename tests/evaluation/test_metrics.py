import pytest

from evaluation.metrics import evaluate, recall_at_k, reciprocal_rank


def test_recall_at_k_counts_the_share_of_good_answers_found():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, ["c"], k=3) == 1.0
    assert recall_at_k(ranked, ["c"], k=2) == 0.0
    assert recall_at_k(ranked, ["b", "z"], k=3) == 0.5          # 1 of 2 good answers found


def test_reciprocal_rank_rewards_a_higher_first_hit():
    assert reciprocal_rank(["a", "b", "c"], ["a"]) == 1.0
    assert reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], ["c", "b"]) == 0.5   # the FIRST good answer counts
    assert reciprocal_rank(["a", "b"], ["z"]) == 0.0


def test_evaluate_averages_over_questions_and_lists_the_misses():
    rankings = {"q1": ["a", "x", "y"], "q2": ["x", "y", "z"]}
    items = [
        {"query_id": "1", "query": "q1", "relevant_ids": ["a"]},     # found at rank 1
        {"query_id": "2", "query": "q2", "relevant_ids": ["b"]},     # never found
    ]
    scores, misses = evaluate(lambda query, top_k: rankings[query], items, ks=(1, 3))
    assert scores["recall@1"] == 0.5 and scores["recall@3"] == 0.5
    assert scores["mrr@3"] == 0.5
    assert misses == ["2"]


def test_evaluate_asks_for_the_largest_k_only():
    asked = []

    def search(query, top_k):
        asked.append(top_k)
        return []

    evaluate(search, [{"query_id": "1", "query": "q", "relevant_ids": ["a"]}], ks=(1, 5, 10))
    assert asked == [10]


def test_evaluate_refuses_an_empty_golden_set():
    with pytest.raises(ValueError):
        evaluate(lambda q, k: [], [])