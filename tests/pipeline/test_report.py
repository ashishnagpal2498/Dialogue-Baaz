import pandas as pd

from evaluation import report
from pipeline.prompts import EXAMPLE_OUTPUT


def make(**overrides):
    base = {
        "id": "a", "movie": "Sholay", "dialogue": "Kitne aadmi the",
        "meaning_en": "How many men were there?",
        "situation": "When you want an exact headcount after a group incident.",
        "emotion": ["fear"], "tone": ["dramatic"], "tags": ["count"], "prompt_version": "v2",
    }
    return {**base, **overrides}


def problems(**overrides):
    return report.find_problems(make(**overrides))


def test_a_clean_row_has_no_problems():
    assert problems() == []


def test_movie_name_in_situation_or_tags_is_flagged():
    assert "mentions_movie" in problems(situation="In Sholay style, ask who was there.")
    assert "mentions_movie" in problems(tags=["sholay", "count"])


def test_short_movie_names_are_not_checked():
    assert "mentions_movie" not in problems(movie="Don", situation="When you say don't worry to a friend.")


def test_copied_example_wording_is_flagged():
    assert "copies_example" in problems(situation=EXAMPLE_OUTPUT["situation"])


def test_example_phrases_really_come_from_the_prompt_example():
    # If the example in prompts.py changes, this fails and reminds you to update EXAMPLE_PHRASES.
    for phrase in report.EXAMPLE_PHRASES:
        assert phrase in EXAMPLE_OUTPUT["situation"].lower()


def test_untranslated_meaning_is_flagged():
    assert "not_translated" in problems(meaning_en="Kitne aadmi the, bolo")
    assert "not_translated" in problems(dialogue="Kitne aadmi the?", meaning_en="kitne aadmi the")
    assert "not_translated" not in problems()      # a real translation is fine


def test_first_words_ignores_case_and_punctuation():
    assert report.first_words("Kitne aadmi the?") == ["kitne", "aadmi", "the"]
    assert report.first_words("Don't go, ok") == ["dont", "go", "ok"]


def test_other_only_emotion_is_flagged():
    assert "emotion_other_only" in problems(emotion=["other"])
    assert "emotion_other_only" not in problems(emotion=["other", "fear"])


def test_duplicate_situations_are_flagged():
    df = pd.DataFrame([
        make(id="1"),
        make(id="2", dialogue="Tera kya hoga Kaalia"),                    # same situation as row 1
        make(id="3", dialogue="Ek aur line yahan", situation="Something completely different happens here today."),
    ])
    result = report.add_problems(df)
    assert "duplicate_situation" in result["problems"][0]
    assert "duplicate_situation" in result["problems"][1]
    assert "duplicate_situation" not in result["problems"][2]


def test_review_sheet_is_random_deterministic_and_blank(tmp_path):
    df = pd.DataFrame([make(id=str(i), dialogue=f"line {i} here") for i in range(30)])
    first = report.write_review_sheet(df, n=10, seed=3, path=tmp_path / "s.csv")
    again = report.write_review_sheet(df, n=10, seed=3, path=tmp_path / "s2.csv")
    assert len(first) == 10 and list(first["id"]) == list(again["id"])
    assert (first[report.RATING_COLUMNS] == "").all().all()
    assert first["emotion"].iloc[0] == "fear"


def test_score_ignores_unrated_rows_and_applies_the_threshold(tmp_path, capsys):
    sheet = pd.DataFrame({
        "meaning_ok": ["1", "1", "0", ""],
        "situation_ok": ["1", "1", "1", "1"],
        "emotion_ok": ["", "", "", ""],
    })
    path = tmp_path / "s.csv"
    sheet.to_csv(path, index=False)
    results = report.score_review(path, threshold=0.8)
    assert abs(results["meaning_ok"] - 2 / 3) < 1e-9          # the blank row is not counted
    assert results["situation_ok"] == 1.0
    assert results["emotion_ok"] is None
    out = capsys.readouterr().out
    assert "BELOW THRESHOLD" in out and "PASS" in out