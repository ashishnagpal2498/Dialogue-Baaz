import json

import pytest

from evaluation import retrieval_eval
from pipeline import config
from retrieval.corpus import VARIANTS


def make_row(dialogue_id, dialogue, situation):
    return {
        "id": dialogue_id, "movie": "Sholay", "year": 1975, "dialogue": dialogue, "source_id": "0:0",
        "meaning_en": "meaning here", "situation": situation, "emotion": ["joy"], "tone": ["casual"],
        "tags": [], "enrich_model": "m", "prompt_version": "v2",
    }


ROWS = [
    make_row("a", "Mogambo khush hua", "When a villain is delighted with how his plan is going."),
    make_row("b", "Kitne aadmi the", "When you want an exact headcount after a group incident."),
    make_row("c", "Rishte mein hum tumhare baap", "When you want to remind someone who is really in charge."),
]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENRICHED_JSONL", tmp_path / "enriched.jsonl")
    monkeypatch.setattr(config, "GOLDEN", tmp_path)
    with open(config.ENRICHED_JSONL, "w", encoding="utf-8") as f:
        for row in ROWS:
            f.write(json.dumps(row) + "\n")
    golden = [
        {"query_id": "q1", "query": "I need an exact headcount of who was in the group", "relevant_ids": ["b"]},
        {"query_id": "q2", "query": "show them who is really in charge here", "relevant_ids": ["c"]},
    ]
    for split in ("dev", "test"):
        with open(tmp_path / f"golden_{split}.jsonl", "w", encoding="utf-8") as f:
            for item in golden:
                f.write(json.dumps(item) + "\n")
    return tmp_path


def test_baseline_runs_on_every_variant(workspace):
    results = retrieval_eval.run_baseline("dev", ks=(1, 3))
    assert [r["variant"] for r in results] == VARIANTS
    situation = results[1]
    assert situation["scores"]["recall@3"] == 1.0                         # 3 dialogues, top 3 holds them all
    assert situation["scores"]["recall@1"] == 1.0                         # the situation text shares words with both questions
    assert situation["chance"]["recall@1"] == pytest.approx(1 / 3)
    assert situation["corpus_size"] == 3 and situation["questions"] == 2


def test_raw_hinglish_text_is_worse_than_the_situation_text(workspace):
    results = {r["variant"]: r["scores"] for r in retrieval_eval.run_baseline("dev", ks=(1, 3))}
    assert results["raw"]["recall@1"] < results["situation"]["recall@1"]


def test_results_print_as_a_table(workspace, capsys):
    retrieval_eval.print_results(retrieval_eval.run_baseline("dev", ks=(1, 3)), "dev")
    out = capsys.readouterr().out
    assert "recall@1" in out and "pure luck" in out and "situation" in out