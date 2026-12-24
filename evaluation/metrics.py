"""Scores for a search system. A search system gets a question and returns dialogue ids, best first.

Two questions we ask of every system:
  recall@k  - of the dialogues that would be a good answer, how many are in the top k results?
  mrr       - how high up is the FIRST good answer? (1st place = 1.0, 2nd = 0.5, 3rd = 0.33 ...)
"""


def recall_at_k(ranked_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Share of the good answers that appear in the top k results (0.0 to 1.0)."""
    top = ranked_ids[:k]
    found = [dialogue_id for dialogue_id in relevant_ids if dialogue_id in top]
    return len(found) / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: list[str]) -> float:
    """1 divided by the position of the first good answer. 0.0 if none is in the results."""
    for position, dialogue_id in enumerate(ranked_ids, start=1):
        if dialogue_id in relevant_ids:
            return 1 / position
    return 0.0

def evaluate(search, items: list[dict], ks=(1, 3, 5, 10)) -> tuple[dict, list[str]]:
    """Run `search(query, top_k)` on every golden item.

    Returns (average scores, ids of the questions where no good answer was in the results).
    The misses are the most useful output: read them to see what the system cannot find.
    """
    if not items:
        raise ValueError("no golden items to evaluate on")

    top_k = max(ks)
    totals = {f"recall@{k}": 0.0 for k in ks}
    totals[f"mrr@{top_k}"] = 0.0           # only the top results are searched, so rank beyond top_k counts as 0
    misses = []

    for item in items:
        ranked_ids = search(item["query"], top_k)
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(ranked_ids, item["relevant_ids"], k)
        rank_score = reciprocal_rank(ranked_ids, item["relevant_ids"])
        totals[f"mrr@{top_k}"] += rank_score
        if rank_score == 0:
            misses.append(item["query_id"])

    scores = {name: total / len(items) for name, total in totals.items()}
    return scores, misses

# The key design idea is that a search system is just a function: search(query, top_k) returns a list of dialogue ids, best first. 
# Keyword search, each embedding model, and hybrid search all fit that shape, so one scorer judges them all. 
# The same trick as call_groq: one interface, swap the inside.