from pipeline.load import load_dialogues, parse_dialogues


def test_parses_list_string():
    assert parse_dialogues("['a b', 'c d']") == ["a b", "c d"]


def test_handles_apostrophes_inside_dialogue():
    assert parse_dialogues('["Don\'t go", "Ok"]') == ["Don't go", "Ok"]


def test_bad_input_returns_empty_list():
    for bad in ["", "not a list", None, float("nan"), "['unclosed"]:
        assert parse_dialogues(bad) == []


def test_does_not_execute_code(tmp_path):
    marker = tmp_path / "pwned"
    payload = f"__import__('pathlib').Path(r'{marker}').write_text('x')"
    assert parse_dialogues(payload) == []
    assert not marker.exists()


def test_load_dialogues_one_row_per_dialogue(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text(
        "Movie_name,Movie_release_year,Movie_link,Dialogues\n"
        "Awarapan 2,2026,,\"['a b', 'c d']\"\n"
        "Sholay,1975,,\"['e f']\"\n"
        "Broken,2000,,not a list\n",
        encoding="utf-8",
    )
    df = load_dialogues(csv)
    assert list(df.columns) == ["movie", "year", "dialogue", "source_id"]
    assert len(df) == 3
    assert df["source_id"].is_unique
    assert set(df["movie"]) == {"Awarapan 2", "Sholay"}