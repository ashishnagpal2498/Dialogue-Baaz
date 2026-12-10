import pandas as pd

from pipeline.clean import clean, dedupe_key, normalize_text, stable_id


def make(rows):
    return pd.DataFrame(rows, columns=["movie", "year", "dialogue", "source_id"])


def test_normalize_fixes_quotes_whitespace_and_ellipsis():
    assert normalize_text("  Mere \u2018paas\u2019   maa hai  ") == "Mere 'paas' maa hai"
    assert normalize_text("ruk...jao") == "ruk ... jao"
    assert normalize_text("ruk\u2026 jao") == "ruk ... jao"
    assert normalize_text("ruk  .....   jao") == "ruk ... jao"


def test_dedupe_key_ignores_case_punctuation_and_spacing():
    assert dedupe_key("Mere paas Maa hai!") == dedupe_key("mere  paas, maa hai")


def test_stable_id_is_deterministic_and_movie_specific():
    assert stable_id("Deewaar", "Mere paas maa hai") == stable_id("deewaar", "MERE paas maa hai!")
    assert stable_id("Deewaar", "Mere paas maa hai") != stable_id("Sholay", "Mere paas maa hai")


def test_every_rejection_has_a_reason():
    df = make([
        ["Deewaar", 1975, "Mere paas maa hai", "0:0"],
        ["Deewaar", 1975, "mere paas maa hai!", "0:1"],   # exact duplicate
        ["Deewaar", 1975, "Hmm okay", "0:2"],             # two words
        ["Deewaar", 1975, "word " * 200, "0:3"],          # far too long
        ["Deewaar", 1975, "   ", "0:4"],                  # blank
    ])
    kept, dropped = clean(df)
    assert len(kept) == 1
    assert dict(dropped["drop_reason"].value_counts()) == {
        "exact_duplicate": 1, "too_short": 1, "too_long": 1, "empty": 1,
    }


def test_near_duplicates_are_only_compared_within_one_movie():
    df = make([
        ["Sholay", 1975, "Kitne aadmi the", "0:0"],
        ["Sholay", 1975, "Kitne aadmi they", "0:1"],      # spelling variant
        ["Don", 2006, "Kitne aadmi the", "1:0"],          # same text, different movie: keep
    ])
    kept, dropped = clean(df)
    assert sorted(kept["movie"]) == ["Don", "Sholay"]
    assert list(dropped["drop_reason"]) == ["near_duplicate"]


def test_movie_name_case_does_not_create_duplicates():
    kept, dropped = clean(make([
        ["Don", 2006, "Don ko pakadna mushkil hi nahi", "0:0"],
        ["don", 2006, "Don ko pakadna mushkil hi nahi", "1:0"],
    ]))
    assert len(kept) == 1 and list(dropped["drop_reason"]) == ["exact_duplicate"]


def test_output_columns_and_unique_ids():
    kept, _ = clean(make([
        ["Sholay", 1975, "Kitne aadmi the", "0:0"],
        ["Sholay", 1975, "Tera kya hoga Kaalia", "0:1"],
    ]))
    assert list(kept.columns) == ["id", "movie", "year", "dialogue", "source_id"]
    assert kept["id"].is_unique