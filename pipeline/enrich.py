"""M1 step 3: enrich each dialogue with retrieval-friendly text using an LLM (Groq).

Why: users describe SITUATIONS ("my friend betrayed me"); dialogues are short Hinglish lines.
We generate an English meaning + situation + emotion/tone so M2 can test which text to embed.

Resumable: already-enriched ids are skipped, so you can stop and restart freely.
Try first:  python -m pipeline.enrich --limit 20
"""

# This file contains LLM calling and other part of tool only knows about LLMReply 
# In M3's model comparison, you'll add another function with the same signature rather than rewrite the pipeline

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential
from tqdm import tqdm

from pipeline import config
from pipeline.prompts import PROMPT_VERSION, build_messages
from pipeline.schema import EnrichedDialogue, Enrichment

import threading, time

FAILURES_JSONL = config.PROCESSED / "enrich_failures.jsonl"
 

# When Groq returns a 429, it sends a retry-after header (in seconds). Replace the fixed WAIT with a wait function that obeys it

# MAX_ATTEMPTS = 3                              # per dialogue: 1 try + 2 retries
# WAIT = wait_exponential(multiplier=2, max=30) # 2s, 4s, 8s ... capped at 30s (tests swap this out)

# Ash used for avoiding 429 errors from LLM
MAX_ATTEMPTS = 5          # was 3
SEED = 7 

# ---------------------------------------------------------------- fail fast
# Some errors will NEVER go away however often we retry. Stop on those instead of burning
# through the whole dataset. Keyed by HTTP status code, with the advice we print.
FATAL_STATUS = {
    401: "The API key was rejected. Check GROQ_API_KEY in .env.",
    403: "Access denied. Check your key's permissions, and that your organization can use this model.",
    404: "Model not found. Check the model id in .env against your Groq model list.",
}
NO_RETRY_STATUS = [400, 422]       # bad request: retrying sends the same request, so it fails the same way
MAX_CONSECUTIVE_FAILURES = 5       # safety net: this many failures in a row means something is systematically wrong

# A tiny request, sent once BEFORE the real work. Groq's JSON mode wants the word JSON in the prompt.
PING_MESSAGES = [{"role": "user", "content": 'Reply with this JSON object and nothing else: {"ok": true}'}]

BAD_REQUEST_HINT = ("The API rejected the request. Usual causes: REASONING_EFFORT set for a model that "
                    "does not support it, or another setting this model does not accept.")

_backoff = wait_exponential(multiplier=2, max=30)


def check_setup(call, model: str) -> None:
    """Make ONE tiny call before the real work, so a wrong model name, a bad key or a bad setting
    stops us in seconds instead of after hundreds of failed rows."""
    try:
        call(PING_MESSAGES, model)
    except Exception as exc:
        if is_retryable(exc):
            return          # temporary trouble (rate limit, network): the real run has retries for that
        message = fatal_message(exc, model)
        if message is None:                                          # a 400 or 422
            message = f"{BAD_REQUEST_HINT} (model: {model}, HTTP {status_of(exc)}, details: {str(exc)[:200]})"
        raise SystemExit(f"Setup check failed: {message}") from exc

def status_of(exc) -> int | None:
    """The HTTP status code of an API error, or None for other errors (bad JSON, network...)."""
    return getattr(exc, "status_code", None)


def is_retryable(exc) -> bool:
    """False when trying again cannot help."""
    return status_of(exc) not in list(FATAL_STATUS) + NO_RETRY_STATUS


def fatal_message(exc, model: str) -> str | None:
    """A clear stop message if this error means the whole run cannot work, otherwise None."""
    status = status_of(exc)
    if status in FATAL_STATUS:
        return f"{FATAL_STATUS[status]} (model: {model}, HTTP {status})"
    return None

def _wait_for_retry(retry_state) -> float:
    """How long to sleep before the next attempt.

    Rate-limit errors (HTTP 429) carry a `retry-after` header: the API tells us exactly how long
    to wait. Obey it. For any other error, fall back to exponential backoff.
    """
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    response = getattr(exc, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after:
        try:
            return float(retry_after) + 1          # +1s safety margin
        except ValueError:
            pass
    return _backoff(retry_state)

WAIT = _wait_for_retry

class Throttle:
    """Spaces calls at least `min_interval` seconds apart, across all threads.

    Why: the limit that bites on a free plan is TOKENS PER MINUTE, shared by every worker.
    Retrying after a 429 is the slow way to find that out; spacing calls avoids the 429s.
    """

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:                            # reserve a time slot (fast, under the lock)...
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        time.sleep(max(0.0, slot - now))            # ...then sleep OUTSIDE the lock


_throttle = Throttle(config.MIN_SECONDS_BETWEEN_CALLS)


@dataclass
class LLMReply:
    """What one model call returns. Tokens are what you pay for (and what rate limits count)."""

    text: str
    prompt_tokens: int
    completion_tokens: int

class BadReply(ValueError):
    """The API answered, but the answer is unusable. Keeps the text so we can read it later."""

    def __init__(self, message: str, text: str | None = None):
        super().__init__(message)
        self.text = text


class EnrichError(Exception):
    """Raised when a dialogue fails for good. Carries what we need to diagnose it."""

    def __init__(self, message: str, error_type: str, raw_reply: str | None, status_code: int | None = None):
        super().__init__(message)
        self.error_type = error_type    # e.g. "RateLimitError", "ValidationError", "BadReply"
        self.raw_reply = raw_reply      # the model's last reply, if there was one
        self.status_code = status_code

@lru_cache(maxsize=1)
def _client():
    """Create the Groq client once and reuse it (lru_cache remembers the first result)."""
    from groq import Groq   # imported here so tests and other modules do not need the package

    if not config.GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY is not set. Put it in .env (see .env.example).")
    # max_retries=0: the SDK would otherwise retry silently on its own. We want ONE retry policy,
    # and we want to see failures, so retrying is handled by enrich_one below.
    return Groq(api_key=config.GROQ_API_KEY, max_retries=0)


def call_groq(messages: list[dict], model: str) -> LLMReply:
    _throttle.wait() 

    #Ash Changing the model effort as 
    extra = {}
    if config.REASONING_EFFORT:                     # only some models accept this parameter
        extra["reasoning_effort"] = config.REASONING_EFFORT

    response = _client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        response_format={"type": "json_object"},
        max_completion_tokens=config.MAX_COMPLETION_TOKENS,   # a hard cap on cost per call
        **extra,
    )
    choice = response.choices[0]
    # On a reasoning model the "thinking" shares the completion budget. If it runs out, the answer
    # is cut off (or empty). Say so clearly instead of letting it surface as a confusing JSON error.
    if choice.finish_reason == "length" or not choice.message.content:
        raise BadReply(f"reply cut off or empty (finish_reason={choice.finish_reason}); "
                       "lower REASONING_EFFORT or raise MAX_COMPLETION_TOKENS",
                       text=choice.message.content)
    return LLMReply(
        text=choice.message.content,
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
    )

def enrich_one(row: dict, call, model: str) -> tuple[EnrichedDialogue, int, int]:
    """Enrich ONE row. Returns (record, prompt_tokens, completion_tokens), counting every attempt."""
    messages = build_messages(row["movie"], row["dialogue"])
    prompt_tokens = completion_tokens = 0
    last_text = None # Claude the most recent raw reply, kept so a failure can show it

    # Retrying re-runs the block until it succeeds or attempts run out (then reraise=True raises
    # the LAST error). Network errors, rate limits AND invalid replies all land here, because
    # parsing happens inside the block: an unparseable reply is simply asked again.
    try:
        for attempt in Retrying(stop=stop_after_attempt(MAX_ATTEMPTS), wait=WAIT, reraise=True, retry=retry_if_exception(is_retryable)):
            with attempt:
                reply = call(messages, model)
                last_text = reply.text
                prompt_tokens += reply.prompt_tokens        # failed attempts still cost tokens
                completion_tokens += reply.completion_tokens
                enrichment = Enrichment.from_llm_json(reply.text)
    except Exception as exc:
        # After the last retry, re-raise with the evidence attached. A BadReply carries its own text.
        raw = last_text if last_text is not None else getattr(exc, "text", None)
        raise EnrichError(str(exc), type(exc).__name__, raw, status_of(exc)) from exc

    year = None if pd.isna(row.get("year")) else int(row["year"])   # blank years arrive as NaN
    record = EnrichedDialogue(
        id=row["id"], movie=row["movie"], year=year, dialogue=row["dialogue"],
        source_id=row.get("source_id"),
        **enrichment.model_dump(),
        enrich_model=model, prompt_version=PROMPT_VERSION,
    )
    return record, prompt_tokens, completion_tokens

def done_ids(path) -> set[str]:
    """Ids already enriched. The output file is our checkpoint."""
    # Claude This works because your ids are stable hashes from Piece 2, so a re-run can't shift them. 
    # A 14,000-call job will get interrupted.
    ids: set[str] = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue   # a crash can leave the last line half-written: ignore it, redo that row
    return ids


def run(limit: int = 0, workers: int = 3, call=call_groq, model: str = config.ENRICH_MODEL) -> dict:
    df = pd.read_csv(config.CLEAN_CSV, dtype={"id": str, "source_id": str})
    already = done_ids(config.ENRICHED_JSONL)
    todo = df[~df["id"].isin(already)]
    # Claude Shuffle (the same way every time). Without this, --limit 500 would enrich the FIRST 500 rows
    # of the CSV, a biased slice. Shuffled, any prefix of the run is a random sample of the whole
    # dataset, so you can stop whenever the budget runs out and still have an unbiased subset.
 
    todo = todo.sample(frac=1, random_state=SEED)

    if limit:
        todo = todo.head(limit)
    rows = todo.to_dict("records")

    stats = {"ok": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "remaining": len(df) - len(already)}
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    failures_in_a_row = 0
    # "a" = append. Existing results are never overwritten.
    with open(config.ENRICHED_JSONL, "a", encoding="utf-8") as out, \
         open(FAILURES_JSONL, "a", encoding="utf-8") as bad, \
         ThreadPoolExecutor(max_workers=workers) as pool:

        # Threads fit here: each call mostly WAITS on the network, so several can overlap.
        futures = {pool.submit(enrich_one, row, call, model): row for row in rows}

        # as_completed yields futures as they finish. Only THIS loop writes to the files, so no
        # two threads ever write at once and we need no locks.
        # Ash Tqdm - displays progress bar in terminal
        for future in tqdm(as_completed(futures), total=len(futures)):
            row = futures[future]
            try:
                record, p_tokens, c_tokens = future.result()
            except Exception as exc:   # one bad row must not kill a 14,000-row run
                bad.write(json.dumps({
                    "id": row["id"],
                    "error_type": getattr(exc, "error_type", type(exc).__name__),
                    "error": str(exc)[:300],
                    "status_code": status_of(exc),
                    "raw_reply": (getattr(exc, "raw_reply", None) or "")[:1500],   # enough to read, not huge
                }, ensure_ascii=False) + "\n")
                bad.flush()
                stats["failed"] += 1
                failures_in_a_row += 1
                # Fail fast. Rule 1: an error that can never succeed (wrong model, bad key) stops the run.
                # Rule 2: a run of failures in a row means something is systematically wrong.
                stop_reason = fatal_message(exc, model)
                if stop_reason is None and failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                    stop_reason = f"{failures_in_a_row} failures in a row. Last error: {str(exc)[:200]}"
                if stop_reason:
                    for waiting in futures:
                        waiting.cancel()        # rows that have not started yet are skipped
                    raise SystemExit(f"Stopping early: {stop_reason}\n"
                                     f"Rows finished so far are saved. Fix the cause, then run the same command to continue.")

                continue
            failures_in_a_row = 0
            out.write(record.model_dump_json() + "\n")
            out.flush()   # push to disk now, so a crash loses at most the in-flight rows
            stats["ok"] += 1
            stats["prompt_tokens"] += p_tokens
            stats["completion_tokens"] += c_tokens

    stats["remaining"] -= stats["ok"]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="0 = everything not yet enriched")
    ap.add_argument("--workers", type=int, default=3, help="parallel calls; lower it if you hit rate limits")
    args = ap.parse_args()

    check_setup(call_groq, config.ENRICH_MODEL)      # fail in seconds if the setup is wrong
    stats = run(args.limit, args.workers)
    print(f"model={config.ENRICH_MODEL} prompt={PROMPT_VERSION}")
    print(f"enriched={stats['ok']} failed={stats['failed']} (see {FAILURES_JSONL.name})")
    if stats["ok"]:
        print(stats)
        per_row = (stats["prompt_tokens"] + stats["completion_tokens"]) / stats["ok"]
        print(f"tokens per row: {per_row:.0f} "
              f"(prompt {stats['prompt_tokens'] / stats['ok']:.0f}, "
              f"completion {stats['completion_tokens'] / stats['ok']:.0f})")
        print(f"rows still to do: {stats['remaining']}  ->  about {per_row * stats['remaining']:,.0f} tokens")


if __name__ == "__main__":
    main()
