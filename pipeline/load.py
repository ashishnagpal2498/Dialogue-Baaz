"""Step 1 of the data pipeline: turn the Kaggle CSV (one row per MOVIE) into a table
with one row per DIALOGUE.

    python -m pipeline.load                      # uses data/raw/dialogues.csv
    python -m pipeline.load path/to/file.csv
"""
import ast
import sys

import pandas as pd
import json
from pipeline import config


DEFAULT_CSV = config.RAW / "dialogues.csv"

def parse_dialogues(raw) -> list[str]:
    """Turn the text "['line one', 'line two']" into a real list of strings.

    Never raises: anything unusable becomes [] so one bad row cannot kill the whole load.
    """
    # Guard 1: only non-empty strings are worth parsing. Missing cells arrive as NaN
    # (a float) or None, and blank cells as "" or "   ".
    if not isinstance(raw, str) or not raw.strip():
        return []

        # literal_eval only understands Python *literals* (lists, strings, numbers...). It refuses
    # function calls like __import__('os'), so malicious text cannot run code. eval() would run it.
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        # ValueError: valid Python but not a literal (e.g. a function call)
        # SyntaxError: not valid Python at all ("not a list", "['unclosed")
        # MemoryError / RecursionError: absurdly large or deeply nested input
        return []
    # Ash Returning [] instead of raising - one bad row can't stop the load of thousands.

    # Guard 2: the text could be a valid literal of the wrong shape (e.g. "'just a string'").
    if not isinstance(parsed, list):
        return []

    # Guard 3: keep only strings, in case the list contains numbers or nested lists.
    return [item for item in parsed if isinstance(item, str)]


def load_dialogues(path=DEFAULT_CSV) -> pd.DataFrame:
    """Read the CSV and return columns: movie, year, dialogue, source_id (one row per dialogue)."""
    df = pd.read_csv(path)

    # Fail early with a clear message if the file is not what we expect.
    needed = {"Movie_name", "Movie_release_year", "Dialogues"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}. Found: {list(df.columns)}")

    n_movies = len(df)  # remember this now; explode() below changes the row count

    # Snake_case names are easier to use downstream.
    df = df.rename(columns={"Movie_name": "movie", "Movie_release_year": "year"})

    # Years can be blank or messy. Coerce bad values to <NA>; "Int64" (capital I) is pandas'
    # integer type that allows missing values, so 1975 does not turn into 1975.0.
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Remember each movie's row position BEFORE exploding. It becomes part of source_id.
    df["movie_idx"] = range(len(df))

    # Each cell becomes a Python list (possibly empty).
    df["dialogue"] = df["Dialogues"].map(parse_dialogues)
    no_dialogues = (df["dialogue"].map(len) == 0).sum()

    # explode(): one row per list item; the other columns are repeated for each item.
    # An empty list becomes one row holding NaN, which we drop right after.
    df = df.explode("dialogue").dropna(subset=["dialogue"])

    df["pos"] = df.groupby("movie_idx").cumcount() #Ash - sequentially numbering group items
    df["source_id"] = df["movie_idx"].astype(str) + ":" + df["pos"].astype(str)

    out = df[["movie", "year", "dialogue", "source_id"]].reset_index(drop=True)
    print(f"movies in CSV: {n_movies}")
    print(f"movies with no usable dialogues: {no_dialogues}")
    print(f"dialogues loaded: {len(out)}")

    # Ash Testing output of the loader
    # print(df.shape)
    # print(df.sample(5, random_state=1))
    return out

def load_enriched(path=None) -> pd.DataFrame:
    path = path or config.ENRICHED_JSONL

    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])

if __name__ == "__main__":
    load_dialogues(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV)