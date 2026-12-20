"""Unit tests for preprocessing and label mapping."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import LABEL_MAP, LABELS, clean_text, load_raw_data, prepare_dataframe  # noqa: E402


def test_label_map_matches_dataset_classes():
    assert LABEL_MAP == {0: "Hate speech", 1: "Offensive language", 2: "Neither"}
    assert LABELS == ["Hate speech", "Offensive language", "Neither"]


def test_clean_text_removes_noise_and_keeps_meaningful_words():
    raw = (
        "RT @user1: Check https://example.com &amp; <b>this</b> #ScienceProject "
        "isn't bad at all!!! 123"
    )
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "@user1" not in cleaned
    assert "#" not in cleaned
    assert "123" not in cleaned
    assert "scienceproject" in cleaned
    assert "isn't" in cleaned or "isnt" in cleaned or "isn" in cleaned  # negation retained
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


def test_dataset_schema_and_classes():
    df = load_raw_data()
    assert len(df) == 24783
    assert set(df["class"].unique()) == {0, 1, 2}
    prepared = prepare_dataframe()
    assert len(prepared) == 24780
    assert prepared["label"].isin(LABELS).all()
    # The reference notebook mapped class 2 ("Neither") to NaN then to 0 (hate).
    # Verify our mapping keeps class 2 as "Neither".
    assert (prepared.loc[prepared["class"] == 2, "label"] == "Neither").all()
