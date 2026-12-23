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

class ApiError(Exception):
    """Looks like the Groq SDK's errors: an exception with an HTTP status_code."""

    def __init__(self, status_code, message="api error"):
        super().__init__(message)
        self.status_code = status_code


def make_rows(count):
    pd.DataFrame({
        "id": [f"id{i}" for i in range(count)], "movie": ["M"] * count, "year": [2000] * count,
        "dialogue": [f"line number {i}" for i in range(count)], "source_id": [f"{i}:0" for i in range(count)],
    }).to_csv(config.CLEAN_CSV, index=False)


def test_which_errors_are_retryable():
    for status in (400, 401, 403, 404, 422):
        assert not enrich.is_retryable(ApiError(status))
    for error in (ApiError(429), ApiError(500), ApiError(503), RuntimeError("boom"), ConnectionError()):
        assert enrich.is_retryable(error)


def test_permanent_errors_are_not_retried(workspace):
    calls = []

    def bad_request(messages, model):
        calls.append(1)
        raise ApiError(400)

    enrich.run(limit=1, workers=1, call=bad_request, model="fake")
    assert len(calls) == 1                                  # not MAX_ATTEMPTS
    entry = json.loads(open(enrich.FAILURES_JSONL).readline())
    assert entry["status_code"] == 400


def test_wrong_model_during_a_run_stops_it(workspace):
    make_rows(20)
    calls = []

    def model_not_found(messages, model):
        calls.append(1)
        time.sleep(0.01)                                    # like a real network call, so the stop can overtake the queue
        raise ApiError(404, "model does not exist")

    with pytest.raises(SystemExit) as stop:
        enrich.run(workers=1, call=model_not_found, model="gpt-oss-20bb")
    assert len(calls) < 20                                  # it stopped instead of trying every row
    assert "Model not found" in str(stop.value) and "gpt-oss-20bb" in str(stop.value)


def test_bad_key_stops_the_run(workspace):
    def rejected(messages, model):
        raise ApiError(401)

    with pytest.raises(SystemExit) as stop:
        enrich.run(workers=1, call=rejected, model="fake")
    assert "GROQ_API_KEY" in str(stop.value)


def test_many_failures_in_a_row_stop_the_run(workspace):
    make_rows(20)
    calls = []

    def always_garbage(messages, model):
        calls.append(1)
        time.sleep(0.01)
        return LLMReply("not json", 1, 1)

    with pytest.raises(SystemExit) as stop:
        enrich.run(workers=1, call=always_garbage, model="fake")
    assert len(calls) < 20 * enrich.MAX_ATTEMPTS            # it did not grind through all 20 rows
    assert "failures in a row" in str(stop.value)


def test_a_success_resets_the_failure_count(workspace, monkeypatch):
    monkeypatch.setattr(enrich, "MAX_ATTEMPTS", 1)       # one call per row, so call number = row number
    make_rows(9)
    count = {"n": 0}

    def pattern(messages, model):
        count["n"] += 1
        time.sleep(0.01)                                 # like a real network call, so results arrive one by one, in call order
        if count["n"] == 5:                              # rows 1-4 fail, row 5 works, rows 6-9 fail
            return good_call(messages, model)
        return LLMReply("not json", 1, 1)

    stats = enrich.run(workers=1, call=pattern, model="fake")
    assert (stats["ok"], stats["failed"]) == (1, 8)


def test_setup_check_makes_exactly_one_call_and_passes():
    calls = []

    def fine(messages, model):
        calls.append(messages)
        return LLMReply('{"ok": true}', 5, 5)

    enrich.check_setup(fine, "m")
    assert len(calls) == 1
    assert "JSON" in calls[0][0]["content"]                 # JSON mode needs the word JSON in the prompt


def test_setup_check_stops_on_a_wrong_model_after_one_call():
    calls = []

    def model_not_found(messages, model):
        calls.append(1)
        raise ApiError(404)

    with pytest.raises(SystemExit) as stop:
        enrich.check_setup(model_not_found, "gpt-oss-20bb")
    assert len(calls) == 1
    assert "Model not found" in str(stop.value) and "gpt-oss-20bb" in str(stop.value)


def test_setup_check_explains_a_rejected_setting():
    def rejected(messages, model):
        raise ApiError(400, "reasoning_effort is not supported with this model")

    with pytest.raises(SystemExit) as stop:
        enrich.check_setup(rejected, "some-model")
    assert "REASONING_EFFORT" in str(stop.value)


def test_setup_check_ignores_temporary_trouble():
    for error in (ApiError(429), ApiError(503), ConnectionError("network")):
        def flaky(messages, model, error=error):
            raise error
        enrich.check_setup(flaky, "m")                      # no exception: the real run will retry