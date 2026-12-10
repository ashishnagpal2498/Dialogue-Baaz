import json

import pandas as pd
import pytest
from tenacity import wait_none

from pipeline import config, enrich
from pipeline.enrich import LLMReply, done_ids
from pipeline.prompts import PROMPT_VERSION
import time
from types import SimpleNamespace


GOOD_JSON = json.dumps({
    "meaning_en": "Do not worry about it",
    "situation": "When a friend is anxious about something outside their control.",
    "emotion": ["hope"], "tone": ["casual"], "tags": ["reassurance"],
})


def good_call(messages, model):
    return LLMReply(GOOD_JSON, prompt_tokens=100, completion_tokens=20)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A throwaway data folder with 3 cleaned dialogues, so tests never touch real data."""
    monkeypatch.setattr(config, "PROCESSED", tmp_path)
    monkeypatch.setattr(config, "CLEAN_CSV", tmp_path / "clean.csv")
    monkeypatch.setattr(config, "ENRICHED_JSONL", tmp_path / "enriched.jsonl")
    monkeypatch.setattr(enrich, "FAILURES_JSONL", tmp_path / "failures.jsonl")
    monkeypatch.setattr(enrich, "WAIT", wait_none())          # no real sleeping between retries
    pd.DataFrame({
        "id": ["a", "b", "c"], "movie": ["M1", "M2", "M3"], "year": [None, 1975, 2001],
        "dialogue": ["line one here", "line two here", "line three here"],
        "source_id": ["0:0", "1:0", "2:0"],
    }).to_csv(config.CLEAN_CSV, index=False)
    return tmp_path


def test_run_enriches_then_resumes(workspace):
    assert enrich.run(limit=2, workers=1, call=good_call, model="fake")["ok"] == 2
    assert enrich.run(workers=1, call=good_call, model="fake")["ok"] == 1     # only the leftover row
    assert done_ids(config.ENRICHED_JSONL) == {"a", "b", "c"}


def test_records_carry_receipts_and_blank_year_becomes_none(workspace):
    enrich.run(workers=1, call=good_call, model="fake-model")
    records = {r["id"]: r for r in map(json.loads, open(config.ENRICHED_JSONL))}   # rows come back shuffled
    assert records["a"]["year"] is None and records["b"]["year"] == 1975
    assert records["a"]["enrich_model"] == "fake-model"
    assert records["a"]["prompt_version"] == PROMPT_VERSION
    assert records["a"]["emotion"] == ["hope"]


def test_token_usage_is_summed(workspace):
    stats = enrich.run(workers=1, call=good_call, model="fake")
    assert (stats["prompt_tokens"], stats["completion_tokens"]) == (300, 60)


def test_a_failed_call_is_retried(workspace):
    calls = []

    def flaky(messages, model):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("429 rate limit")
        return good_call(messages, model)

    stats = enrich.run(limit=1, workers=1, call=flaky, model="fake")
    assert (stats["ok"], stats["failed"], len(calls)) == (1, 0, 2)


def test_unparseable_replies_are_logged_not_fatal_and_retried_next_run(workspace):
    bad = lambda messages, model: LLMReply("sorry, no", 10, 2)
    stats = enrich.run(workers=1, call=bad, model="fake")
    assert (stats["ok"], stats["failed"]) == (0, 3)
    assert len(open(enrich.FAILURES_JSONL).readlines()) == 3
    assert enrich.run(workers=1, call=good_call, model="fake")["ok"] == 3     # failures are not "done"


def test_done_ids_ignores_a_half_written_last_line(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b", "mea', encoding="utf-8")
    assert done_ids(path) == {"a"}


# After groq call limits

def _retry_state(exc, attempt=1):
    return SimpleNamespace(outcome=SimpleNamespace(exception=lambda: exc), attempt_number=attempt)


def test_wait_obeys_the_retry_after_header():
    exc = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "7"}))
    assert enrich._wait_for_retry(_retry_state(exc)) == 8.0        # 7s + 1s margin


def test_wait_falls_back_to_exponential_backoff():
    assert enrich._wait_for_retry(_retry_state(RuntimeError("boom"), attempt=1)) == 2
    assert enrich._wait_for_retry(_retry_state(RuntimeError("boom"), attempt=3)) == 8


def test_throttle_spaces_calls_apart():
    throttle = enrich.Throttle(0.05)
    start = time.monotonic()
    for _ in range(3):
        throttle.wait()
    assert time.monotonic() - start >= 0.09        # first call is free, then 2 x 0.05s


def test_throttle_of_zero_never_waits():
    throttle = enrich.Throttle(0)
    start = time.monotonic()
    for _ in range(50):
        throttle.wait()
    assert time.monotonic() - start < 0.05


def test_limit_takes_a_random_sample_not_the_first_rows(workspace):
    pd.DataFrame({
        "id": [f"id{i}" for i in range(200)], "movie": ["M"] * 200, "year": [2000] * 200,
        "dialogue": [f"line number {i}" for i in range(200)], "source_id": [f"{i}:0" for i in range(200)],
    }).to_csv(config.CLEAN_CSV, index=False)
    enrich.run(limit=20, workers=1, call=good_call, model="fake")
    assert done_ids(config.ENRICHED_JSONL) != {f"id{i}" for i in range(20)}