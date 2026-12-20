"""Shared inference utilities: load the trained model and analyse text.

Used by both the Flask prototype (``app/app.py``) and the command-line tool
(``src/predict.py``) so that they always apply identical preprocessing,
thresholds and explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse

from preprocess import LABELS, clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hate_speech_model.joblib"

DEFAULT_SETTINGS: dict[str, Any] = {
    "threshold": 0.5,
    "monitor_hate": True,
    "monitor_offensive": True,
    "blur_flagged": True,
    "alert_sound": True,
    "sensitivity_preset": "balanced",
}

SEVERITY_BY_CATEGORY = {
    "Hate speech": "high",
    "Offensive language": "medium",
    "Neither": "none",
}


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

    def __init__(self, artifact_path: str | Path = DEFAULT_MODEL_PATH):
        artifact_path = Path(artifact_path)
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {artifact_path}. "
                "Run `python src/train_model.py` first."
            )
        artifact = joblib.load(artifact_path)
        self.model = artifact["model"]
        self.vectorizer = artifact["vectorizer"]
        self.labels: list[str] = artifact.get("labels", LABELS)
        self.metadata: dict[str, Any] = artifact.get("metadata", {})
        self._feature_names = self.vectorizer.get_feature_names_out()

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    def analyze(self, text: str, settings: dict[str, Any] | None = None) -> DetectionResult:
        """Classify a piece of text and apply user monitoring preferences."""
        settings = {**DEFAULT_SETTINGS, **(settings or {})}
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

        threshold = float(settings.get("threshold", 0.5))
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
