"""Text preprocessing utilities for the Hate Speech Detection project.

The reference notebook in the CBSE AI Cookbook repository cleans tweets with
regular expressions and NLTK stopwords.  This module keeps the same idea but:

* decodes HTML entities (the Twitter dataset contains ``&amp;``, ``&#128514;`` …),
* strips retweet markers, mentions, hashtag symbols, URLs and numbers,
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

# Stop words minus negations (negations carry sentiment / intent information).
_NEGATIONS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing", "neither",
    "nowhere", "cannot", "can't", "don't", "doesn't", "didn't", "won't",
    "wouldn't", "shouldn't", "couldn't", "isn't", "aren't", "wasn't",
    "weren't", "ain't", "hasn't", "haven't", "hadn't", "mustn't",
}
STOP_WORDS: set[str] = set(ENGLISH_STOP_WORDS) - _NEGATIONS

_PUNCT_RE = re.compile(r"[%s]" % re.escape(string.punctuation))
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_RT_RE = re.compile(r"\brt\b\s*@\w+:?")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_HTML_TAG_RE = re.compile(r"<.*?>+")
_DIGIT_WORD_RE = re.compile(r"\w*\d\w*")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalise a raw tweet into a space-separated string of useful tokens."""
    text = html.unescape(str(text)).lower()
    text = _URL_RE.sub(" ", text)
    text = _RT_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(r" \1 ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _DIGIT_WORD_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    tokens = [word for word in text.split() if word not in STOP_WORDS and len(word) > 1]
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


def save_processed_data(df: pd.DataFrame, path: str | Path = PROCESSED_DATA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
