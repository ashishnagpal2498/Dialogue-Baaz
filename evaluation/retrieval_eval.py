"""Step M2: score search systems on the golden set.

    python -m evaluation.retrieval_eval                                      # keyword baseline, DEV questions
    python -m evaluation.retrieval_eval --system embedding --model sentence-transformers/all-MiniLM-L6-v2
"""
import argparse
import json
import time

from evaluation.metrics import evaluate
from pipeline import config
from retrieval.corpus import VARIANTS, load_corpus
from retrieval.embedding import EmbeddingSearch, load_model
from retrieval.keyword import KeywordSearch


def load_golden(split: str = "dev") -> list[dict]:
    path = config.GOLDEN / f"golden_{split}.jsonl"
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def run_system(make_search, split: str = "dev", ks=(1, 3, 5, 10)) -> list[dict]:
    """Score one search system on every text variant. Returns one result row per variant.

    `make_search(ids, texts)` builds the system for one variant, for example KeywordSearch.
    """
    items = load_golden(split)
    results = []
    for variant in VARIANTS:
        ids, texts = load_corpus(variant)

        start = time.perf_counter()
        search = make_search(ids, texts)           # for an embedding model this is the slow part: it reads every dialogue
        index_seconds = time.perf_counter() - start

        start = time.perf_counter()
        scores, misses = evaluate(search, items, ks)
        ms_per_question = (time.perf_counter() - start) / len(items) * 1000

        chance = {f"recall@{k}": min(k / len(ids), 1.0) for k in ks}   # what pure luck would score
        results.append({"variant": variant, "scores": scores, "misses": misses, "chance": chance,
                        "corpus_size": len(ids), "questions": len(items),
                        "index_seconds": index_seconds, "ms_per_question": ms_per_question})
    return results


def run_baseline(split: str = "dev", ks=(1, 3, 5, 10)) -> list[dict]:
    """The keyword baseline."""
    return run_system(KeywordSearch, split, ks)


def embedding_system(model_name: str, device: str = "cpu"):
    """A make_search function for one embedding model."""
    model = load_model(model_name, device)                 # load once, reuse it for all three text variants

    def make_search(ids, texts):
        return EmbeddingSearch(ids, texts, model)

    return make_search


def print_results(results: list[dict], split: str, system: str = "keyword") -> None:
    first = results[0]
    print(f"system: {system}   split: {split}   questions: {first['questions']}   "
          f"dialogues searched: {first['corpus_size']}")
    names = list(first["scores"])
    print(f"{'':<12}" + "".join(f"{name:>11}" for name in names) + f"{'index (s)':>11}{'ms/question':>13}")
    for result in results:
        print(f"{result['variant']:<12}" + "".join(f"{result['scores'][name]:>11.3f}" for name in names)
              + f"{result['index_seconds']:>11.2f}{result['ms_per_question']:>13.1f}")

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
    ap.add_argument("--system", default="keyword", choices=["keyword", "embedding"])
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="embedding model name")

    ap.add_argument("--device", default="cpu", help='"cpu" (safe) or "mps" (Mac GPU, can crash on some macOS versions)')

    args = ap.parse_args()
    if args.split == "test":
        print("WARNING: the test split is for the FINAL check only. Tuning on it makes your scores meaningless.\n")

    if args.system == "keyword":
        results = run_baseline(args.split)
        label = "keyword"
    else:
        results = run_system(embedding_system(args.model, args.device), args.split)
        label = args.model
    print_results(results, args.split, label)


if __name__ == "__main__":
    main()