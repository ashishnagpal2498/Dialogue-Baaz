"""Step M2.1: score search systems on the golden set.

    python -m evaluation.retrieval_eval                  # keyword baseline on the DEV questions

Every search system is just a function:  search(query, top_k) -> list of dialogue ids, best first.
So keyword search, embedding models and hybrid search can all be scored by the same code.
"""
import argparse
import json

from evaluation.metrics import evaluate
from pipeline import config
from retrieval.corpus import VARIANTS, load_corpus
from retrieval.keyword import KeywordSearch


def load_golden(split: str = "dev") -> list[dict]:
    path = config.GOLDEN / f"golden_{split}.jsonl"
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def run_baseline(split: str = "dev", ks=(1, 3, 5, 10)) -> list[dict]:
    """Score the keyword baseline on every text variant. Returns one result row per variant."""
    items = load_golden(split)
    results = []
    for variant in VARIANTS:
        ids, texts = load_corpus(variant)
        scores, misses = evaluate(KeywordSearch(ids, texts), items, ks)
        chance = {f"recall@{k}": min(k / len(ids), 1.0) for k in ks}   # what pure luck would score
        results.append({"variant": variant, "scores": scores, "misses": misses,
                        "chance": chance, "corpus_size": len(ids), "questions": len(items)})
    return results


def print_results(results: list[dict], split: str) -> None:
    first = results[0]
    print(f"split: {split}   questions: {first['questions']}   dialogues searched: {first['corpus_size']}")
    names = list(first["scores"])
    print(f"{'':<12}" + "".join(f"{name:>11}" for name in names))
    for result in results:
        print(f"{result['variant']:<12}" + "".join(f"{result['scores'][name]:>11.3f}" for name in names))

    luck_cells = ""
    for name in names:
        if name in first["chance"]:
            luck_cells += f"{first['chance'][name]:>11.3f}"
        else:
            luck_cells += f"{'':>11}"                  # no chance figure for the mrr column
    print(f"{'pure luck':<12}{luck_cells}")

    print("\nquestions with no good answer in the top results (raw / situation / both):",
          [len(result["misses"]) for result in results])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()
    if args.split == "test":
        print("WARNING: the test split is for the FINAL check only. Tuning on it makes your scores meaningless.\n")
    print_results(run_baseline(args.split), args.split)


if __name__ == "__main__":
    main()