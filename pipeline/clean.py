"""Step 2 of the data pipeline: clean the loaded dialogues.

    python -m pipeline.clean

Reads   the CSV via pipeline.load (data/raw/dialogues.csv)
Writes  data/interim/dialogues_clean.csv    (rows we keep)
        data/interim/dialogues_dropped.csv  (rows we reject, each with a drop_reason)
"""
import hashlib
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

from pipeline import config
from pipeline.load import load_dialogues

# Thresholds are starting guesses. Tune them by READING dialogues_dropped.csv, not by feel.
MIN_WORDS = 3              # "Hmm okay" is not a quotable dialogue
MAX_CHARS = 400            # very long "dialogues" are usually scene dumps
NEAR_DUP_THRESHOLD = 92    # 0-100 similarity above which two lines in one movie count as the same
DROPPED_CSV = config.INTERIM / "dialogues_dropped.csv"

_SMART_PUNCTUATION = {
    "\u2018": "'", "\u2019": "'",    # curly single quotes
    "\u201c": '"', "\u201d": '"',    # curly double quotes
    "\u2013": "-", "\u2014": "-",    # en dash, em dash
}
_ELLIPSIS = re.compile(r"\s*\.{2,}\s*")   # "..", "...", "....." with any spaces around


def normalize_text(text) -> str:
    """Make text consistent but still readable. This is what users will eventually SEE."""
    # NFKC folds look-alike characters together (and turns the single "…" character into "...").
    # Ash It basically converts stylized characters into its standard equivalent
    text = unicodedata.normalize("NFKC", str(text))
    for fancy, plain in _SMART_PUNCTUATION.items():
        text = text.replace(fancy, plain)
    text = _ELLIPSIS.sub(" ... ", text)       # every pause marker becomes exactly " ... "
    return re.sub(r"\s+", " ", text).strip()  # collapse tabs, newlines and double spaces


def dedupe_key(text) -> str:
    """Aggressive version used ONLY to compare lines, never shown to anyone."""
    text = normalize_text(text).lower()
    text = re.sub(r"[^\w\s]", "", text)       # drop punctuation
    return re.sub(r"\s+", " ", text).strip()
    # Claude - The [^\w\s] regex is fine for your romanized Hinglish, but it would strip vowel signs from Devanagari script. Revisit it if you ever add Hindi-script data.

def stable_id(movie: str, dialogue: str) -> str:
    """Same movie + same line always gives the same id, even if the CSV row order changes."""
    raw = f"{dedupe_key(movie)}|{dedupe_key(dialogue)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

def _mark(df: pd.DataFrame, mask: pd.Series, reason: str) -> None:
    # Ash - Series is like a column in spreadsheet and DataFrame is 2-D tabular structure
    """Label rows that match `mask` and are still alive. The FIRST rule to reject a row wins."""
    df.loc[mask & df["drop_reason"].isna(), "drop_reason"] = reason


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept, dropped). Nothing is deleted silently: every rejection has a reason."""
    df = df.copy()

    # 1. Normalize the text, and build comparison keys.
    df["movie"] = df["movie"].map(normalize_text)
    df["dialogue"] = df["dialogue"].map(normalize_text)
    df["movie_key"] = df["movie"].map(dedupe_key)
    df["key"] = df["dialogue"].map(dedupe_key)
    df["drop_reason"] = None   # None means "still alive"

    # 2. Cheap rules first.
    _mark(df, (df["movie_key"] == "") | (df["key"] == ""), "empty")
    _mark(df, df["dialogue"].str.split().str.len() < MIN_WORDS, "too_short")
    _mark(df, df["dialogue"].str.len() > MAX_CHARS, "too_long")

    # 3. Exact duplicates: same movie, same line once case and punctuation are ignored.
    #    duplicated() flags every repeat AFTER the first, which is the copy we keep.
    alive = df[df["drop_reason"].isna()]
    repeats = alive.duplicated(subset=["movie_key", "key"], keep="first")
    _mark(df, df.index.isin(repeats[repeats].index), "exact_duplicate")


    # 4. Near duplicates: spelling variants of the same line, compared only inside one movie
    #    (about 7 lines per movie, so this is cheap and avoids false matches across movies).
    for _, group in df[df["drop_reason"].isna()].groupby("movie_key", sort=False):
        kept_keys: list[str] = []
        for idx, key in zip(group.index, group["key"]):
            if any(fuzz.token_sort_ratio(key, other) >= NEAR_DUP_THRESHOLD for other in kept_keys):
                df.at[idx, "drop_reason"] = "near_duplicate"
            else:
                kept_keys.append(key)


    # 5. Split into kept and dropped dataframes, and give the kept rows their stable ids.
    kept = df[df["drop_reason"].isna()].copy()
    kept["id"] = [stable_id(m, d) for m, d in zip(kept["movie"], kept["dialogue"])]
    assert kept["id"].is_unique, "duplicate ids: the dedupe rules above have a gap"  # fail loudly

    dropped = df[df["drop_reason"].notna()][["movie", "year", "dialogue", "source_id", "drop_reason"]]
    kept = kept[["id", "movie", "year", "dialogue", "source_id"]].reset_index(drop=True)
    return kept, dropped.reset_index(drop=True)


def main() -> None:
    kept, dropped = clean(load_dialogues())
    config.INTERIM.mkdir(parents=True, exist_ok=True)
    kept.to_csv(config.CLEAN_CSV, index=False, encoding="utf-8")
    dropped.to_csv(DROPPED_CSV, index=False, encoding="utf-8")

    print(f"kept   : {len(kept)}  ({kept['movie'].nunique()} movies)")
    print(f"dropped: {len(dropped)}")
    print(dropped["drop_reason"].value_counts().to_string())
    print(f"wrote {config.CLEAN_CSV}\nwrote {DROPPED_CSV}")


if __name__ == "__main__":
    main()