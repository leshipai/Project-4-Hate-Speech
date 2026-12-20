"""Tests for the trained model artifact, loader and inference utilities."""

import json
import sys
from pathlib import Path

import joblib
import pytest
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    HateSpeechDetector,
    ModelLoadError,
    check_sklearn_version,
    ensure_model,
    load_artifact,
    summarize_result,
)

BORDERLINE_TEXT = (
    "Don't really care if a fighters black, white, yellow or Dalmatian. "
    "If he is good he is good."
)


@pytest.fixture(scope="module")
def detector():
    return HateSpeechDetector()


def test_metrics_file_meets_minimum_quality():
    metrics = json.loads((PROJECT_ROOT / "models" / "metrics.json").read_text())
    tm = metrics["test_metrics"]
    assert tm["accuracy"] >= 0.88
    assert tm["macro_f1"] >= 0.73
    assert tm["hate_speech_recall"] >= 0.45
    assert len(tm["confusion_matrix"]) == 3
    assert sum(sum(row) for row in tm["confusion_matrix"]) == metrics["split_sizes"]["test"]
    # Deduplication happens before splitting, and the tree is pruned.
    assert metrics["dataset_rows_used"] == 23806
    assert metrics["deduplication"]["duplicates_removed"] == 972
    assert metrics["best_params"]["ccp_alpha"] > 0
    assert metrics["tree_leaves"] <= 200
    assert metrics["tuning"]["cv_folds"] == 5


def test_artifact_records_versions_and_thresholds():
    meta = joblib.load(DEFAULT_MODEL_PATH)["metadata"]
    assert meta["sklearn_version"] == sklearn.__version__
    assert meta["python_version"] and meta["pandas_version"] and meta["numpy_version"]
    thresholds = meta["thresholds"]
    assert set(thresholds) == {"low", "balanced", "high"}
    # Low sensitivity = higher threshold; high sensitivity = lower threshold.
    assert thresholds["low"]["value"] > thresholds["balanced"]["value"] > thresholds["high"]["value"]
    for info in thresholds.values():
        assert 0.05 <= info["value"] <= 0.95
        assert 0.0 <= info["oof_precision"] <= 1.0
        assert 0.0 <= info["oof_recall"] <= 1.0
    assert meta["recommended_threshold"] == thresholds["balanced"]["value"]
    assert meta["high_recall_threshold"] == thresholds["high"]["value"]


def test_sklearn_version_warning_helper():
    assert check_sklearn_version({"sklearn_version": "0.0"}) is not None
    assert check_sklearn_version({"sklearn_version": sklearn.__version__}) is None
    assert check_sklearn_version({}) is None


def test_loader_rejects_corrupt_or_missing_artifact(tmp_path):
    corrupt = tmp_path / "broken.joblib"
    corrupt.write_text("this is not a joblib file")
    with pytest.raises(ModelLoadError):
        load_artifact(corrupt)
    with pytest.raises(ModelLoadError):
        load_artifact(tmp_path / "missing.joblib")
    with pytest.raises(ModelLoadError):
        ensure_model(corrupt, allow_retrain=False)
    with pytest.raises(ModelLoadError):
        ensure_model(tmp_path / "missing.joblib", allow_retrain=False)


def test_detector_defaults_come_from_metadata(detector):
    assert detector.default_settings["threshold"] == detector.presets["balanced"]
    assert detector.presets["balanced"] == detector.metadata["thresholds"]["balanced"]["value"]
    assert detector.presets["high"] < detector.presets["balanced"] < detector.presets["low"]
    summary = detector.threshold_summary()
    assert "High sensitivity" in summary and "recall" in summary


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
    assert "kill" in result.signals  # decision-path explanation tokens


def test_offensive_text_is_flagged_medium_severity(detector):
    result = detector.analyze("You are a fucking idiot and a piece of shit.")
    assert result.predicted_label == "Offensive language"
    assert result.flagged is True
    assert result.severity == "medium"


def test_threshold_and_category_settings_change_flagging(detector):
    # Borderline example: predicted Hate speech at 47%, just below the balanced preset (0.52).
    default = detector.analyze(BORDERLINE_TEXT)
    assert default.probabilities["Hate speech"] < detector.presets["balanced"]
    assert default.flagged is False

    sensitive = detector.analyze(
        BORDERLINE_TEXT, {**detector.default_settings, "threshold": detector.presets["high"]}
    )
    assert sensitive.flagged is True
    assert sensitive.severity == "high"

    manual = detector.analyze(BORDERLINE_TEXT, {**detector.default_settings, "threshold": 0.3})
    assert manual.flagged is True

    hate_off = detector.analyze(
        "You are a fucking idiot and a piece of shit.",
        {**detector.default_settings, "monitor_hate": True, "monitor_offensive": False},
    )
    assert hate_off.flagged is False


def test_empty_text_returns_neutral(detector):
    result = detector.analyze("   !!! 123 ")
    assert result.predicted_label == "Neither"
    assert result.flagged is False
    assert result.probabilities["Neither"] == 1.0


def test_predict_cli_json_uses_metadata_threshold(capsys, detector):
    import predict

    # Default CLI threshold comes from artifact metadata (balanced preset), not a hard-coded 0.5.
    assert predict.main(["--json", BORDERLINE_TEXT]) == 0
    default = json.loads(capsys.readouterr().out)
    assert default["predicted_label"] == "Hate speech"
    assert default["flagged"] is False
    assert default["settings"]["threshold"] == detector.presets["balanced"]

    # A manual --threshold override still works.
    assert predict.main(["--json", "--threshold", "0.3", BORDERLINE_TEXT]) == 0
    override = json.loads(capsys.readouterr().out)
    assert override["flagged"] is True
    assert override["severity"] == "high"


def test_batch_and_summary(detector):
    texts = ["Good morning everyone!", "Go kill yourself, nobody wants you here."]
    results = detector.analyze_batch(texts, detector.default_settings)
    assert len(results) == 2
    summary = summarize_result(results[1])
    assert "FLAGGED" in summary
    assert "Hate speech" in summary
    as_dict = results[0].to_dict()
    assert as_dict["predicted_label"] == "Neither"
    assert "probabilities" in as_dict
