import numpy as np
import pytest

from retrieval.embedding import EmbeddingSearch

import sys
import types

from retrieval.embedding import load_model


def test_load_model_uses_the_cpu_unless_told_otherwise(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, name, device=None):
            calls.append((name, device))

    fake_library = types.ModuleType("sentence_transformers")
    fake_library.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)

    load_model("some/model")
    load_model("some/model", device="mps")
    assert calls == [("some/model", "cpu"), ("some/model", "mps")]
    

class BagOfWords:
    """A toy 'embedding model': one dimension per known word. Texts that share words point the same way."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.seen = []                                   # every text it was asked to embed

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        rows = []
        for text in texts:
            words = text.lower().split()
            rows.append([words.count(word) for word in self.vocabulary])
        return np.array(rows, dtype=float)


VOCABULARY = ["headcount", "group", "villain", "plan", "charge"]
IDS = ["a", "b", "c"]
TEXTS = ["villain plan", "headcount group", "charge"]


def test_every_stored_vector_has_length_one():
    search = EmbeddingSearch(IDS, TEXTS, BagOfWords(VOCABULARY))
    lengths = np.linalg.norm(search.vectors, axis=1)
    assert lengths == pytest.approx([1.0, 1.0, 1.0])


def test_the_closest_meaning_ranks_first():
    search = EmbeddingSearch(IDS, TEXTS, BagOfWords(VOCABULARY))
    assert search("need a headcount of the group", top_k=3)[0] == "b"
    assert search("the villain has a plan", top_k=1) == ["a"]


def test_top_k_limits_the_results():
    search = EmbeddingSearch(IDS, TEXTS, BagOfWords(VOCABULARY))
    assert len(search("group", top_k=2)) == 2


def test_equal_scores_keep_corpus_order_so_results_repeat():
    search = EmbeddingSearch(["a", "b", "c"], ["same", "same", "same"], BagOfWords(["same"]))
    assert search("same", top_k=3) == ["a", "b", "c"]
    assert search("same", top_k=3) == ["a", "b", "c"]


def test_a_text_with_no_known_words_does_not_crash():
    search = EmbeddingSearch(IDS, TEXTS, BagOfWords(VOCABULARY))
    assert len(search("nothing here matches", top_k=3)) == 3          # zero vector: all scores are 0


def test_prefixes_are_added_to_documents_and_questions():
    model = BagOfWords(VOCABULARY)
    search = EmbeddingSearch(IDS, TEXTS, model, doc_prefix="passage: ", query_prefix="query: ")
    search("group", top_k=1)
    assert model.seen[0] == "passage: villain plan"
    assert model.seen[-1] == "query: group"