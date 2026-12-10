"""
    This file generates a report for the enriched dataset we have created
    Why review before the golden set

    Everything downstream trusts these enriched texts: embeddings, search, evals. 
    If the enrichment has bad situation text, you'd build the golden set on sand. So you spot-check it first, with a rule you set in advance.
"""
import argparse
import json
from collections import Counter

import pandas as pd

from pipeline import config
from pipeline.prompts import EXAMPLE_OUTPUT

# Decide this number BEFORE you look at results, otherwise you will bend it to fit what you see.
ACCEPT_THRESHOLD = 0.85

REVIEW_SHEET = config.PROCESSED / "review_sheet.csv"
RATING_COLUMNS = ["meaning_ok", "situation_ok", "emotion_ok"]

# Phrases that only appear in the prompt's example. If a situation contains one of them,
# the model probably copied the example. If you change the example in prompts.py, change these too.
EXAMPLE_PHRASES = ["exam results", "pending decision", "calm them down"]

# Movie names shorter than this are not checked: "don" would match the word "don't".
MIN_NAME_LENGTH = 4

PROBLEM_NAMES = ["mentions_movie", "copies_example", "not_translated",
                 "emotion_other_only", "duplicate_situation"]

def load_enriched(path=None) -> pd.DataFrame:
    path = path or config.ENRICHED_JSONL

    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def first_words(text: str, count: int = 3) -> list[str]:
    """First few words, lowercase, no punctuation. 'Kitne aadmi the?' -> ['kitne', 'aadmi', 'the']"""
    for mark in [".", ",", "!", "?", ";", ":", "'", '"']:
        text = text.replace(mark, "")
    return text.lower().split()[:count]


def find_problems(row: dict) -> list[str]:
    """Names of the simple checks that ONE enriched row fails. These are suspects, not proof."""
    problems = []
    movie = row["movie"].lower()
    situation = row["situation"].lower()
    tags = " ".join(row["tags"]).lower()

    # 1. The prompt forbids the movie name in "situation" and "tags".
    if len(movie) >= MIN_NAME_LENGTH and (movie in situation or movie in tags):
        problems.append("mentions_movie")

    # 2. The model copied wording from the prompt's example.
    for phrase in EXAMPLE_PHRASES:
        if phrase in situation:
            problems.append("copies_example")
            break

    # 3. The "English meaning" starts with the same 3 words as the dialogue: probably not translated.
    if first_words(row["meaning_en"]) == first_words(row["dialogue"]):
        problems.append("not_translated")

    # 4. "other" is the only emotion: the model found no fit in our list.
    if row["emotion"] == ["other"]:
        problems.append("emotion_other_only")

    return problems

def add_problems(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'problems' column: a list of check names for each row."""
    df = df.copy()
    rows = df.to_dict("records")

    # Count how many rows share each situation text.
    counts = {}
    for row in rows:
        text = row["situation"].lower().strip()
        counts[text] = counts.get(text, 0) + 1

    all_problems = []
    for row in rows:
        problems = find_problems(row)
        # Same situation text on different dialogues: too generic to tell them apart.
        if counts[row["situation"].lower().strip()] > 1:
            problems.append("duplicate_situation")
        all_problems.append(problems)

    df["problems"] = all_problems
    return df


def print_summary(df: pd.DataFrame) -> None:
    df = add_problems(df)
    print(f"enriched rows: {len(df)}   prompt versions: {sorted(df['prompt_version'].unique())}")

    print("\nchecks (how many rows fail each):")
    for name in PROBLEM_NAMES:
        count = sum(1 for problems in df["problems"] if name in problems)
        print(f"  {name:<22} {count} of {len(df)}")

    # If most situations start with the same words, search will have a hard time telling them apart.
    openings = []
    for situation in df["situation"]:
        openings.append(" ".join(situation.lower().split()[:3]))
    print("\nmost common situation openings:")
    for text, count in Counter(openings).most_common(5):
        print(f"  {count:>4}  {text}")

    emotions = Counter()
    for item in df["emotion"]:
        emotions.update(item)
    tones = Counter()
    for item in df["tone"]:
        tones.update(item)
    print("\nemotions:", emotions.most_common(8))
    print("tones   :", tones.most_common(6))


def write_review_sheet(df: pd.DataFrame, n: int, seed: int = 1, path=REVIEW_SHEET):
    df = add_problems(df)
    sample = df.sample(min(n, len(df)), random_state=seed)   # random, not "the first n"

    sheet = pd.DataFrame()
    sheet["id"] = sample["id"]
    sheet["movie"] = sample["movie"]
    sheet["dialogue"] = sample["dialogue"]
    sheet["meaning_en"] = sample["meaning_en"]
    sheet["situation"] = sample["situation"]
    sheet["emotion"] = ["|".join(items) for items in sample["emotion"]]
    sheet["tone"] = ["|".join(items) for items in sample["tone"]]
    sheet["problems"] = ["|".join(items) for items in sample["problems"]]
    for column in RATING_COLUMNS:
        sheet[column] = ""              # you fill these with 1 (good) or 0 (bad)
    sheet["notes"] = ""

    sheet.to_csv(path, index=False, encoding="utf-8")
    return sheet


def score_review(path=REVIEW_SHEET, threshold: float = ACCEPT_THRESHOLD) -> dict:
    sheet = pd.read_csv(path, dtype=str).fillna("")

    results = {}
    for column in RATING_COLUMNS:
        ratings = [value.strip() for value in sheet[column] if value.strip() in ("0", "1")]
        if len(ratings) == 0:
            results[column] = None                      # nothing rated yet
        else:
            results[column] = ratings.count("1") / len(ratings)

    rows_with_missing_rating = 0
    for _, row in sheet.iterrows():
        for column in RATING_COLUMNS:
            if row[column].strip() not in ("0", "1"):
                rows_with_missing_rating += 1
                break

    print(f"rows in sheet: {len(sheet)}   rows with a missing rating: {rows_with_missing_rating}")
    for column, value in results.items():
        if value is None:
            print(f"  {column:<14} not rated yet")
        elif value >= threshold:
            print(f"  {column:<14} {value:.0%}  PASS   (threshold {threshold:.0%})")
        else:
            print(f"  {column:<14} {value:.0%}  BELOW THRESHOLD   (threshold {threshold:.0%})")
    return results

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("summary")
    review = sub.add_parser("review")
    review.add_argument("--n", type=int, default=50)
    sub.add_parser("score")
    args = ap.parse_args()

    if args.command == "summary":
        print_summary(load_enriched())
    elif args.command == "review":
        sheet = write_review_sheet(load_enriched(), args.n)
        print(f"wrote {len(sheet)} rows to {REVIEW_SHEET}\nOpen it, fill {RATING_COLUMNS} with 1 or 0, then run: score")
    else:
        score_review()


if __name__ == "__main__":
    main()
