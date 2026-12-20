"""Tests for the trained model artifact and inference utilities."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import DEFAULT_SETTINGS, HateSpeechDetector, summarize_result  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    return HateSpeechDetector()


def test_metrics_file_meets_minimum_quality():
    metrics = json.loads((PROJECT_ROOT / "models" / "metrics.json").read_text())
    tm = metrics["test_metrics"]
    assert tm["accuracy"] >= 0.85
    assert tm["macro_f1"] >= 0.70
    assert tm["hate_speech_recall"] >= 0.45
    assert len(tm["confusion_matrix"]) == 3
    assert sum(sum(row) for row in tm["confusion_matrix"]) == metrics["split_sizes"]["test"]


def test_neutral_text_is_not_flagged(detector):
    result = detector.analyze("Just finished my morning walk in the park, the weather is lovely!")
    assert result.predicted_label == "Neither"
    assert result.flagged is False
    assert result.severity == "none"
    probs = result.probabilities
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_hateful_text_is_flagged_high_severity(detector):
    result = detector.analyze("Go kill yourself, nobody wants you here.")
    assert result.predicted_label == "Hate speech"
    assert result.flagged is True
    assert result.severity == "high"
    assert "Hate speech" in result.categories_triggered
    assert result.signals  # decision path explanation tokens


def test_offensive_text_is_flagged_medium_severity(detector):
    result = detector.analyze("You are a fucking idiot and a piece of shit.")
    assert result.predicted_label == "Offensive language"
    assert result.flagged is True
    assert result.severity == "medium"


def test_threshold_and_category_settings_change_flagging(detector):
    text = "Get out of my country you dirty criminals, we hate you."
    default = detector.analyze(text)
    assert default.probabilities["Hate speech"] < 0.5  # borderline at default threshold
    assert default.flagged is False

    sensitive = detector.analyze(text, {"threshold": 0.3})
    assert sensitive.flagged is True

    hate_off = detector.analyze(
        "You are a fucking idiot and a piece of shit.",
        {"monitor_hate": True, "monitor_offensive": False},
    )
    assert hate_off.flagged is False


def test_empty_text_returns_neutral(detector):
    result = detector.analyze("   !!! 123 ")
    assert result.predicted_label == "Neither"
    assert result.flagged is False
    assert result.probabilities["Neither"] == 1.0


def test_batch_and_summary(detector):
    texts = ["Good morning everyone!", "Go kill yourself, nobody wants you here."]
    results = detector.analyze_batch(texts, DEFAULT_SETTINGS)
    assert len(results) == 2
    summary = summarize_result(results[1])
    assert "FLAGGED" in summary
    assert "Hate speech" in summary
    as_dict = results[0].to_dict()
    assert as_dict["predicted_label"] == "Neither"
    assert "probabilities" in as_dict
