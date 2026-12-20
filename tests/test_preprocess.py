"""Unit tests for preprocessing, label mapping and deduplication."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import (  # noqa: E402
    LABEL_MAP,
    LABELS,
    clean_text,
    deduplicate_dataframe,
    load_raw_data,
    prepare_dataframe,
)


@pytest.fixture(scope="module")
def prepared():
    return prepare_dataframe()


def test_label_map_matches_dataset_classes():
    assert LABEL_MAP == {0: "Hate speech", 1: "Offensive language", 2: "Neither"}
    assert LABELS == ["Hate speech", "Offensive language", "Neither"]


def test_clean_text_removes_noise_and_keeps_meaningful_words():
    raw = (
        "RT @user1: Check https://example.com &amp; <b>this</b> #ScienceProject "
        "isn't bad at all!!! 123"
    )
    cleaned = clean_text(raw)
    tokens = cleaned.split()
    assert "http" not in cleaned
    assert "@user1" not in cleaned
    assert "#" not in cleaned
    assert "123" not in cleaned
    assert "scienceproject" in tokens
    assert "bad" in tokens
    # "isn't" is expanded to "is not" before punctuation removal; "is" is a stopword,
    # but the negation "not" survives (previously it was dropped as the letter "t").
    assert "not" in tokens
    assert "isnt" not in cleaned and "isn" not in cleaned
    assert "amp" not in cleaned


def test_clean_text_keeps_negations():
    cleaned = clean_text("I do not hate anyone, never have")
    assert "not" in cleaned.split()
    assert "never" in cleaned.split()


def test_clean_text_handles_empty_and_html_entities():
    assert clean_text("") == ""
    assert clean_text("!!! ??? 12345") == ""
    cleaned = clean_text("I &lt;3 coffee &#128514;")
    assert "coffee" in cleaned


@pytest.mark.parametrize(
    "text,expected",
    [
        ("You can't be serious", {"not"}),
        ("I don't hate you", {"not", "hate"}),
        ("you aren't bad and never will be", {"not", "bad", "never"}),
        ("I don't hate you, you aren't bad and never will be", {"not", "hate", "bad", "never"}),
        ("I don\u2019t hate you", {"not", "hate"}),  # curly apostrophe
        ("I won't stop, she's wrong", {"not", "stop", "wrong"}),
    ],
)
def test_contractions_and_negations_are_preserved(text, expected):
    tokens = set(clean_text(text).split())
    assert expected <= tokens
    assert not ({"don", "aren", "isn", "won"} & tokens)
    assert clean_text(text) != ""


@pytest.mark.parametrize(
    "text,must_contain,must_not_contain",
    [
        ("this is b1tch behaviour", {"bitch", "behaviour"}, {"b1tch"}),
        ("I h8 you", {"hate"}, {"h8"}),
        ("haaaaate you", {"haate"}, {"haaaaate"}),
        ("nooooo way", {"no", "way"}, {"nooooo"}),
        ("sooo good", {"good"}, {"sooo"}),
        ("you are a 3rd rate idiot", {"rate", "idiot"}, {"3rd", "ird"}),
        ("dial 911 now", {"dial"}, {"911"}),
    ],
)
def test_obfuscation_and_repeated_letters_are_normalised(text, must_contain, must_not_contain):
    tokens = set(clean_text(text).split())
    assert must_contain <= tokens
    assert not (must_not_contain & tokens)


def test_dataset_schema_and_classes():
    df = load_raw_data()
    assert len(df) == 24783
    assert set(df["class"].unique()) == {0, 1, 2}
    prepared = prepare_dataframe()
    assert len(prepared) == 24778
    assert prepared["clean_text"].str.len().gt(0).all()
    assert prepared["label"].isin(LABELS).all()
    # The reference notebook mapped class 2 ("Neither") to NaN then to 0 (hate).
    # Verify our mapping keeps class 2 as "Neither".
    assert (prepared.loc[prepared["class"] == 2, "label"] == "Neither").all()


def test_deduplication_before_splitting(prepared):
    deduped, report = deduplicate_dataframe(prepared)
    assert report["rows_before"] == len(prepared) == 24778
    assert report["rows_after"] == len(deduped) == 23806
    assert report["duplicates_removed"] == 972
    assert report["conflicting_label_groups"] == 42
    assert deduped["clean_text"].is_unique
    # Dropping duplicates must not change the label mapping.
    assert set(deduped["class"].unique()) == {0, 1, 2}
