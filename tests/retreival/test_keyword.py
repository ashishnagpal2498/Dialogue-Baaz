import json

import pytest

from pipeline import config
from retrieval import corpus, keyword


def make_row(dialogue_id, dialogue, situation, meaning="meaning here"):
    return {
        "id": dialogue_id, "movie": "Sholay", "year": 1975, "dialogue": dialogue, "source_id": "0:0",
        "meaning_en": meaning, "situation": situation, "emotion": ["joy"], "tone": ["casual"],
        "tags": [], "enrich_model": "m", "prompt_version": "v2",
    }


def test_text_variants():
    row = make_row("a", "Mogambo khush hua", "When a villain is delighted.")
    assert corpus.text_for(row, "raw") == "Mogambo khush hua"
    assert corpus.text_for(row, "situation") == "When a villain is delighted."
    assert corpus.text_for(row, "both") == "Mogambo khush hua meaning here When a villain is delighted."
    with pytest.raises(ValueError):
        corpus.text_for(row, "nonsense")


def test_load_corpus_returns_ids_and_texts_in_the_same_order(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENRICHED_JSONL", tmp_path / "enriched.jsonl")
    with open(config.ENRICHED_JSONL, "w", encoding="utf-8") as f:
        f.write(json.dumps(make_row("a", "line one", "first situation")) + "\n")
        f.write(json.dumps(make_row("b", "line two", "second situation")) + "\n")
    ids, texts = corpus.load_corpus("situation")
    assert ids == ["a", "b"] and texts == ["first situation", "second situation"]


def test_words_of_ignores_case_punctuation_and_stopwords():
    assert keyword.words_of("The Group, was HERE!") == {"group", "here"}


def test_keyword_search_ranks_by_shared_words():
    ids = ["a", "b", "c"]
    texts = ["happy villain plan", "exact headcount group", "who is in charge"]
    search = keyword.KeywordSearch(ids, texts)
    assert search("I need an exact headcount of the group", top_k=3)[0] == "b"
    assert len(search("anything", top_k=2)) == 2


def test_keyword_search_breaks_ties_by_corpus_order():
    search = keyword.KeywordSearch(["a", "b", "c"], ["x", "y", "z"])      # no word matches anything
    assert search("nothing matches", top_k=3) == ["a", "b", "c"]
    assert search("nothing matches", top_k=3) == ["a", "b", "c"]           # and it repeats