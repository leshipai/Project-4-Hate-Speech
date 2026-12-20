"""Text preprocessing utilities for the Hate Speech Detection project.

The reference notebook in the CBSE AI Cookbook repository cleans tweets with
regular expressions and NLTK stopwords.  This module keeps the same idea but:

* decodes HTML entities (the Twitter dataset contains ``&amp;``, ``&#128514;`` …),
* strips retweet markers, mentions, hashtag symbols, URLs and numbers,
* expands English contractions **before** punctuation removal so negations such as
  "don't" and "can't" are preserved instead of being silently deleted,
* normalises simple obfuscation ("b1tch" -> "bitch", "h8" -> "hate") and repeated
  letters ("haaaate" -> "haate") instead of dropping those tokens,
* uses scikit-learn's bundled English stop-word list (no NLTK download needed),
* keeps negation words such as "not" / "never" because they flip meaning,
* maps the dataset's ``class`` column correctly:
  0 -> Hate speech, 1 -> Offensive language, 2 -> Neither.
"""

from __future__ import annotations

import html
import re
import string
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_MAP: dict[int, str] = {
    0: "Hate speech",
    1: "Offensive language",
    2: "Neither",
}
LABELS: list[str] = [LABEL_MAP[i] for i in sorted(LABEL_MAP)]
LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in LABEL_MAP.items()}

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "twitter_data.csv"
PROCESSED_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "processed" / "cleaned_dataset.csv"
)

# Contractions are expanded before punctuation is stripped.  Without this,
# "don't" becomes "don t", the one-letter "t" is dropped, and the negation is
# lost entirely ("You can't be serious" even cleaned to an empty string).
_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan'?t\b"), "can not"),
    (re.compile(r"\bwon'?t\b"), "will not"),
    (re.compile(r"\bshan'?t\b"), "shall not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
]

# Negations are kept after contraction expansion.  Only tokens that can still
# exist at this point are listed (e.g. "don't" has already become "do not").
_NEGATIONS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing", "neither",
    "nowhere", "cannot",
}
STOP_WORDS: set[str] = set(ENGLISH_STOP_WORDS) - _NEGATIONS

_PUNCT_RE = re.compile(r"[%s]" % re.escape(string.punctuation))
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_RT_RE = re.compile(r"\brt\b\s*@\w+:?")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_HTML_TAG_RE = re.compile(r"<.*?>+")
_MIXED_TOKEN_RE = re.compile(r"\w*\d\w*")
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_REPEAT_ONE_RE = re.compile(r"(.)\1+")
_WHITESPACE_RE = re.compile(r"\s+")

# Common "leetspeak" substitutions.  Applied only to tokens that mix letters
# and digits, so ordinary words are never touched.
_LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "ate",
})


def _fix_digit_token(match: re.Match[str]) -> str:
    """Keep/translate obfuscated words, drop pure numbers and ordinals."""
    token = match.group(0)
    if _ORDINAL_RE.match(token):
        return " "
    if re.search(r"[a-z]", token):
        fixed = token.translate(_LEET_MAP)
        # Drop tokens that still contain digits or collapse to junk ("b4" -> "ba").
        if not re.search(r"\d", fixed) and len(fixed) >= 3:
            return fixed
    return " "


def _normalise_repeats(word: str) -> str:
    """Collapse 3+ repeated letters, but keep real words like "no" intact."""
    collapsed_once = _REPEAT_ONE_RE.sub(r"\1", word)
    if collapsed_once in STOP_WORDS or collapsed_once in _NEGATIONS:
        return collapsed_once
    return _REPEAT_RE.sub(r"\1\1", word)


def clean_text(text: object) -> str:
    """Normalise a raw tweet into a space-separated string of useful tokens."""
    text = html.unescape(str(text)).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _URL_RE.sub(" ", text)
    text = _RT_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(r" \1 ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    for pattern, replacement in _CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = _PUNCT_RE.sub(" ", text)
    text = _MIXED_TOKEN_RE.sub(_fix_digit_token, text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    tokens: list[str] = []
    for word in text.split():
        word = _normalise_repeats(word)
        if word not in STOP_WORDS and len(word) > 1:
            tokens.append(word)
    return " ".join(tokens)


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Kaggle/Davidson Twitter dataset and validate its schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/download_data.py` first."
        )
    df = pd.read_csv(path)
    required = {"tweet", "class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["tweet", "class"]).copy()
    df["class"] = df["class"].astype(int)
    unknown = set(df["class"].unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Unexpected class values in dataset: {sorted(unknown)}")
    return df


def prepare_dataframe(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Return a cleaned dataframe with ``tweet``, ``clean_text``, ``class`` and ``label``."""
    df = load_raw_data(path)
    df["clean_text"] = df["tweet"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    df["label"] = df["class"].map(LABEL_MAP)
    return df


def deduplicate_dataframe(
    df: pd.DataFrame, subset: str = "clean_text", keep: str = "first"
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop duplicate cleaned texts and report how many rows/labels were affected.

    Duplicates are mostly retweets whose ``RT @user:`` prefix was removed during
    cleaning.  Keeping them would let the same text appear in both the training
    and test splits (leakage), so training deduplicates before splitting.
    """
    before = len(df)
    conflicting_groups = int((df.groupby(subset)["class"].nunique() > 1).sum()) if "class" in df else 0
    deduped = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    return deduped, {
        "rows_before": before,
        "rows_after": len(deduped),
        "duplicates_removed": before - len(deduped),
        "conflicting_label_groups": conflicting_groups,
    }


def save_processed_data(df: pd.DataFrame, path: str | Path = PROCESSED_DATA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
