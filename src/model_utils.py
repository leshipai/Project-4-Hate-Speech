"""Shared inference utilities: load the trained model and analyse text.

Used by both the Flask prototype (``app/app.py``) and the command-line tool
(``src/predict.py``) so that they always apply identical preprocessing,
thresholds and explanations.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from scipy import sparse

from preprocess import LABELS, clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hate_speech_model.joblib"
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train_model.py"

# Base preferences.  The default threshold is replaced by the data-derived
# "balanced" preset whenever a model artifact provides one.
DEFAULT_SETTINGS: dict[str, Any] = {
    "threshold": 0.5,
    "monitor_hate": True,
    "monitor_offensive": True,
    "blur_flagged": True,
    "alert_sound": True,
    "sensitivity_preset": "balanced",
}

# Used only if the artifact has no data-derived thresholds (old artifacts).
FALLBACK_THRESHOLD_PRESETS: dict[str, float] = {
    "low": 0.70,
    "balanced": 0.50,
    "high": 0.30,
}

SEVERITY_BY_CATEGORY = {
    "Hate speech": "high",
    "Offensive language": "medium",
    "Neither": "none",
}


class ModelLoadError(RuntimeError):
    """Raised when the saved model artifact is missing, corrupt or unreadable."""


def check_sklearn_version(metadata: dict[str, Any]) -> str | None:
    """Return a warning message if the artifact was trained on another sklearn minor release."""
    saved = str(metadata.get("sklearn_version") or "").strip()
    if not saved:
        return None
    if saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        return (
            f"Model was trained with scikit-learn {saved}, but you are running "
            f"{sklearn.__version__}. Predictions may be unreliable; retrain with "
            "`python src/train_model.py`."
        )
    return None


def load_artifact(path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and validate the joblib artifact, warning on a scikit-learn mismatch."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model artifact not found at {path}.")
    try:
        artifact = joblib.load(path)
    except Exception as exc:  # pickled trees raise TypeError/AttributeError/ValueError across versions
        raise ModelLoadError(f"Could not load model artifact {path}: {exc}") from exc
    if not isinstance(artifact, dict) or not {"model", "vectorizer"} <= set(artifact):
        raise ModelLoadError(f"{path} is not a valid SafeSpeak model artifact.")
    message = check_sklearn_version(artifact.get("metadata", {}))
    if message:
        warnings.warn(message, UserWarning, stacklevel=2)
    return artifact


def ensure_model(
    path: str | Path = DEFAULT_MODEL_PATH,
    allow_retrain: bool | None = None,
) -> dict[str, Any]:
    """Load the model artifact; if it is missing or incompatible, retrain once and reload.

    Set the environment variable ``HATESPEECH_AUTO_RETRAIN=0`` (or pass
    ``allow_retrain=False``) to fail with a helpful error instead.
    """
    path = Path(path)
    if allow_retrain is None:
        allow_retrain = os.environ.get("HATESPEECH_AUTO_RETRAIN", "1") != "0"
    try:
        return load_artifact(path)
    except ModelLoadError as first_error:
        if not allow_retrain:
            raise ModelLoadError(
                f"{first_error} Run `python src/train_model.py` to regenerate it."
            ) from first_error
        print(
            f"[model] {first_error} Retraining once with `{TRAIN_SCRIPT.name}` "
            "(this can take a few minutes) ...",
            flush=True,
        )
        try:
            subprocess.run([sys.executable, str(TRAIN_SCRIPT)], check=True)
        except Exception as retrain_exc:
            raise ModelLoadError(
                f"{first_error} Automatic retraining failed: {retrain_exc}"
            ) from retrain_exc
        return load_artifact(path)


@dataclass
class DetectionResult:
    text: str
    cleaned_text: str
    predicted_label: str
    predicted_id: int
    probabilities: dict[str, float]
    flagged: bool
    severity: str
    categories_triggered: list[str]
    signals: list[str]
    settings: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "cleaned_text": self.cleaned_text,
            "predicted_label": self.predicted_label,
            "predicted_id": self.predicted_id,
            "probabilities": self.probabilities,
            "flagged": self.flagged,
            "severity": self.severity,
            "categories_triggered": self.categories_triggered,
            "signals": self.signals,
            "settings": self.settings,
            "created_at": self.created_at,
        }


class HateSpeechDetector:
    """Wrapper around the saved Decision Tree model + CountVectorizer."""

    def __init__(
        self,
        artifact_path: str | Path | None = None,
        allow_retrain: bool | None = None,
    ):
        artifact = ensure_model(artifact_path or DEFAULT_MODEL_PATH, allow_retrain=allow_retrain)
        self.model = artifact["model"]
        self.vectorizer = artifact["vectorizer"]
        self.labels: list[str] = artifact.get("labels", LABELS)
        self.metadata: dict[str, Any] = artifact.get("metadata", {})
        self._feature_names = self.vectorizer.get_feature_names_out()
        self.thresholds_info: dict[str, dict[str, float]] = self.metadata.get("thresholds", {})
        self.presets: dict[str, float] = self._threshold_presets()
        self.default_settings: dict[str, Any] = {
            **DEFAULT_SETTINGS,
            "threshold": self.presets["balanced"],
        }

    def _threshold_presets(self) -> dict[str, float]:
        """Sensitivity presets derived from OOF probabilities, with safe fallbacks."""
        presets: dict[str, float] = {}
        for key, fallback in FALLBACK_THRESHOLD_PRESETS.items():
            info = self.thresholds_info.get(key, {})
            value = info.get("value") if isinstance(info, dict) else None
            if value is None:
                legacy = self.metadata.get(f"{key}_threshold")
                value = legacy if legacy is not None else fallback
            presets[key] = round(min(max(float(value), 0.05), 0.95), 2)
        return presets

    def threshold_summary(self) -> str:
        """Human-readable summary of the data-derived presets for the Settings page."""
        labels = {
            "high": "High sensitivity",
            "balanced": "Balanced",
            "low": "Low sensitivity",
        }
        parts: list[str] = []
        for key in ("high", "balanced", "low"):
            info = self.thresholds_info.get(key, {})
            if info.get("value") is not None:
                parts.append(
                    f"{labels[key]} {info['value']:.2f}: precision {info['oof_precision']:.2f}, "
                    f"recall {info['oof_recall']:.2f} (validation folds)"
                )
        return "; ".join(parts)

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    def analyze(self, text: str, settings: dict[str, Any] | None = None) -> DetectionResult:
        """Classify a piece of text and apply user monitoring preferences."""
        settings = {**self.default_settings, **(settings or {})}
        cleaned = clean_text(text)
        if not cleaned:
            # Nothing informative after cleaning: treat as neutral, not flagged.
            probabilities = {label: 0.0 for label in self.labels}
            probabilities["Neither"] = 1.0
            return DetectionResult(
                text=str(text),
                cleaned_text="",
                predicted_label="Neither",
                predicted_id=self.labels.index("Neither"),
                probabilities=probabilities,
                flagged=False,
                severity="none",
                categories_triggered=[],
                signals=[],
                settings=settings,
            )

        X = self.vectorizer.transform([cleaned])
        proba = self.model.predict_proba(X)[0]
        probabilities = {
            self.labels[i]: float(round(proba[i], 4)) for i in range(len(self.labels))
        }
        predicted_id = int(np.argmax(proba))
        predicted_label = self.labels[predicted_id]

        threshold = float(settings.get("threshold", self.presets["balanced"]))
        threshold = min(max(threshold, 0.0), 1.0)

        triggered: list[str] = []
        p_hate = probabilities.get("Hate speech", 0.0)
        p_offensive = probabilities.get("Offensive language", 0.0)
        if settings.get("monitor_hate", True) and p_hate >= threshold and p_hate > 0:
            triggered.append("Hate speech")
        if settings.get("monitor_offensive", True) and p_offensive >= threshold and p_offensive > 0:
            triggered.append("Offensive language")

        flagged = bool(triggered)
        if "Hate speech" in triggered:
            severity = "high"
        elif "Offensive language" in triggered:
            severity = "medium"
        else:
            severity = "none"

        signals = self._decision_path_tokens(X)

        return DetectionResult(
            text=str(text),
            cleaned_text=cleaned,
            predicted_label=predicted_label,
            predicted_id=predicted_id,
            probabilities=probabilities,
            flagged=flagged,
            severity=severity,
            categories_triggered=triggered,
            signals=signals,
            settings=settings,
        )

    def analyze_batch(
        self, texts: list[str], settings: dict[str, Any] | None = None
    ) -> list[DetectionResult]:
        return [self.analyze(text, settings) for text in texts]

    # ------------------------------------------------------------------
    # Explainability: tokens used on the decision path
    # ------------------------------------------------------------------
    def _decision_path_tokens(self, X: sparse.csr_matrix, limit: int = 8) -> list[str]:
        try:
            path = self.model.decision_path(X)
            nodes = path.indices
            present = set(X.tocoo().col.tolist())
            tokens: list[str] = []
            for node in nodes:
                feature_idx = int(self.model.tree_.feature[node])
                if feature_idx >= 0 and feature_idx in present:
                    token = str(self._feature_names[feature_idx])
                    if token not in tokens:
                        tokens.append(token)
                if len(tokens) >= limit:
                    break
            return tokens
        except Exception:
            return []


def summarize_result(result: DetectionResult) -> str:
    """Human-readable one-block summary for the CLI."""
    probs = ", ".join(f"{k}: {v:.2%}" for k, v in result.probabilities.items())
    flag = "FLAGGED" if result.flagged else "not flagged"
    return (
        f"Text       : {result.text}\n"
        f"Prediction : {result.predicted_label} ({flag}, severity={result.severity})\n"
        f"Confidence : {probs}\n"
        f"Signals    : {', '.join(result.signals) if result.signals else '(none)'}"
    )
