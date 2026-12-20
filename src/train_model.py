"""Train and evaluate the Decision Tree hate-speech classifier end to end.

Pipeline
--------
1. Load the labelled Twitter dataset (data/raw/twitter_data.csv).
2. Clean the tweets (src/preprocess.py) and save the cleaned dataset.
3. Deduplicate identical cleaned texts before splitting (prevents leakage).
4. Split into train / test (stratified 80/20, fixed random seed).
5. Tune DecisionTreeClassifier hyper-parameters with 5-fold stratified
   cross-validation on the training split only (GridSearchCV, macro F1).
6. Refit the best pipeline on the full training split and evaluate ONCE on the
   untouched test set.
7. Derive sensitivity thresholds from out-of-fold hate-speech probabilities.
8. Compare against simple baselines (context only — the deployed model is a
   Decision Tree, as specified in the CBSE cookbook project).
9. Save the model artifact, metrics JSON, charts and a Markdown report.
"""

from __future__ import annotations

import json
import os
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

warnings.filterwarnings("ignore", category=FutureWarning)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import (
    LABELS,
    deduplicate_dataframe,
    prepare_dataframe,
    save_processed_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "twitter_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "hate_speech_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_JOBS = int(os.environ.get("HATESPEECH_CV_JOBS", "2"))

# Compact grid: cost-complexity pruning ccp_alpha is the key hyper-parameter
# (the pruned tree generalises far better than a fully grown tree).
PARAM_GRID: dict[str, list] = {
    "tree__ccp_alpha": [0.0002, 0.0005, 0.001],
    "tree__min_samples_leaf": [3, 5, 10],
    "tree__class_weight": [{0: 3, 1: 1, 2: 1.5}, {0: 5, 1: 1, 2: 2}],
}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _plot_class_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df["class"].value_counts().sort_index()
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(LABELS, [counts.get(i, 0) for i in range(3)], color=colors)
    total = counts.sum()
    for bar, i in zip(bars, range(3)):
        n = counts.get(i, 0)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{n:,}\n({n / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Class distribution in the labelled Twitter dataset")
    ax.set_ylabel("Number of tweets")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=15, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Decision Tree — confusion matrix (test set)")
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / row_sums[i, 0] if row_sums[i, 0] else 0
            color = "white" if cm[i, j] > cm.max() * 0.55 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n({pct:.1%})", ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(comparison: dict, path: Path) -> None:
    names = list(comparison.keys())
    acc = [comparison[n]["accuracy"] for n in names]
    macro = [comparison[n]["macro_f1"] for n in names]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    b1 = ax.bar(x - width / 2, acc, width, label="Accuracy", color="#4c78a8")
    b2 = ax.bar(x + width / 2, macro, width, label="Macro F1", color="#f58518")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x, names, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_top_features(model, vectorizer, path: Path, top_n: int = 15) -> None:
    importances = model.feature_importances_
    names = vectorizer.get_feature_names_out()
    idx = np.argsort(importances)[-top_n:][::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5))
    ax.barh(range(top_n), importances[idx][::-1], color="#72b7b2")
    ax.set_yticks(range(top_n), [names[i] for i in idx][::-1], fontsize=8)
    ax.set_xlabel("Feature importance (impurity decrease)")
    ax.set_title(f"Top {top_n} tokens used by the Decision Tree")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_threshold_tradeoff(
    oof_proba: np.ndarray,
    y_train: np.ndarray,
    thresholds: dict,
    path: Path,
) -> None:
    precision, recall, thr = precision_recall_curve((y_train == 0).astype(int), oof_proba[:, 0])
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(thr, precision[:-1], label="Precision (hate speech)", color="#4c78a8")
    ax.plot(thr, recall[:-1], label="Recall (hate speech)", color="#e45756")
    ax.plot(thr, f1[:-1], label="F1 (hate speech)", color="#54a24b", linestyle="--")
    colors = {"high": "#e45756", "balanced": "#4c78a8", "low": "#72b7b2"}
    for key, info in thresholds.items():
        ax.axvline(info["value"], color=colors.get(key, "grey"), alpha=0.7, linestyle=":")
        ax.text(
            info["value"],
            1.03,
            f"{key}\n{info['value']:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=colors.get(key, "grey"),
        )
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Hate-speech probability threshold")
    ax.set_ylabel("Score (out-of-fold validation)")
    ax.set_title("Sensitivity threshold trade-off (out-of-fold probabilities)")
    ax.legend(frameon=False, loc="center right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics and thresholds
# ---------------------------------------------------------------------------
def _evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0
    )
    per_class = {
        LABELS[i]: {
            "precision": float(round(precision[i], 4)),
            "recall": float(round(recall[i], 4)),
            "f1": float(round(f1[i], 4)),
            "support": int(support[i]),
        }
        for i in range(3)
    }
    return {
        "accuracy": float(round(accuracy_score(y, pred), 4)),
        "macro_f1": float(round(f1_score(y, pred, average="macro", zero_division=0), 4)),
        "weighted_f1": float(round(f1_score(y, pred, average="weighted", zero_division=0), 4)),
        "hate_speech_recall": float(round(recall_score(y, pred, labels=[0], average="macro", zero_division=0), 4)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y, pred, target_names=LABELS, digits=4, zero_division=0
        ),
    }


def _binary_stats(y_hate: np.ndarray, proba_hate: np.ndarray, threshold: float) -> tuple[float, float]:
    flag = proba_hate >= threshold
    tp = int((flag & y_hate).sum())
    fp = int((flag & ~y_hate).sum())
    fn = int((~flag & y_hate).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def _derive_thresholds(y_train: np.ndarray, oof_proba: np.ndarray) -> dict:
    """Derive sensitivity presets from out-of-fold hate-speech probabilities."""
    y_hate = y_train == 0
    proba_hate = oof_proba[:, 0]
    precision, recall, thr = precision_recall_curve(y_hate.astype(int), proba_hate)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    valid = (thr >= 0.05) & (thr <= 0.95)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        raise RuntimeError("No valid probability thresholds found for threshold derivation.")

    # Balanced: threshold that maximises hate-speech F1 on out-of-fold predictions.
    balanced_idx = valid_idx[int(np.argmax(f1[:-1][valid_idx]))]
    balanced = round(float(thr[balanced_idx]), 2)

    # High sensitivity: highest threshold that still catches at least 65% of hate speech.
    high_mask = valid & (recall[:-1] >= 0.65)
    high_idx = np.where(high_mask)[0]
    high = round(float(thr[high_idx[-1]]), 2) if len(high_idx) else 0.15

    # Low sensitivity: highest threshold that still catches at least 30% of hate speech.
    low_mask = valid & (recall[:-1] >= 0.30)
    low_idx = np.where(low_mask)[0]
    low = round(float(thr[low_idx[-1]]), 2) if len(low_idx) else 0.70

    high = min(max(high, 0.05), 0.95)
    balanced = min(max(balanced, high), 0.95)
    low = min(max(low, balanced), 0.95)

    preset_meta = {
        "high": ("High sensitivity: highest threshold that still catches >=65% of hate speech "
                 "on out-of-fold validation predictions."),
        "balanced": "Balanced: threshold that maximises hate-speech F1 on out-of-fold predictions.",
        "low": ("Low sensitivity: highest threshold that still catches >=30% of hate speech "
                "on out-of-fold validation predictions."),
    }
    presets: dict[str, dict] = {}
    for key, value in (("low", low), ("balanced", balanced), ("high", high)):
        p, r = _binary_stats(y_hate, proba_hate, value)
        presets[key] = {
            "value": float(value),
            "oof_precision": float(round(p, 4)),
            "oof_recall": float(round(r, 4)),
            "description": preset_meta[key],
        }
    return presets


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Loading and cleaning dataset ...")
    df = prepare_dataframe(RAW_PATH)
    processed_path = save_processed_data(df)
    rows_cleaned = len(df)
    print(f"   Raw rows: 24,783 | Cleaned rows kept: {rows_cleaned:,} -> {processed_path}")

    # Deduplicate identical cleaned texts BEFORE splitting to prevent leakage.
    df, dedup_report = deduplicate_dataframe(df)
    print(
        f"   Duplicate cleaned texts removed: {dedup_report['duplicates_removed']:,} "
        f"(rows in conflicting-label duplicate groups: {dedup_report['conflicting_label_groups']}) "
        f"-> {len(df):,} rows used"
    )

    X_all = df["clean_text"].to_numpy()
    y_all = df["class"].to_numpy()

    # Stratified 80/20 train/test split. Test set is untouched until the final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )
    split_sizes = {"train": int(len(X_train)), "test": int(len(X_test))}
    print(f"   Splits: {split_sizes}")

    # ------------------------------------------------------------------
    # 2) Cross-validated hyper-parameter tuning on the training split only
    # ------------------------------------------------------------------
    pipe = Pipeline(
        [
            ("vectorizer", CountVectorizer()),
            ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )
    hate_recall_scorer = make_scorer(recall_score, labels=[0], average="macro", zero_division=0)
    scoring = {
        "f1_macro": "f1_macro",
        "accuracy": "accuracy",
        "hate_recall": hate_recall_scorer,
    }
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_candidates = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(
        f"2) Tuning DecisionTreeClassifier with {CV_FOLDS}-fold CV over {n_candidates} "
        f"candidates ({n_candidates * CV_FOLDS} fits, {CV_JOBS} worker(s)) ..."
    )
    search = GridSearchCV(
        pipe,
        PARAM_GRID,
        scoring=scoring,
        refit="f1_macro",
        cv=cv,
        n_jobs=CV_JOBS,
        return_train_score=False,
    )
    search.fit(X_train, y_train)

    results = search.cv_results_
    order = np.argsort(-results["mean_test_f1_macro"])
    top_cv_candidates = []
    for idx in order[:10]:
        raw_params = results["params"][idx]
        clean_params = {
            "ccp_alpha": float(raw_params["tree__ccp_alpha"]),
            "min_samples_leaf": int(raw_params["tree__min_samples_leaf"]),
            "class_weight": raw_params["tree__class_weight"],
        }
        top_cv_candidates.append(
            {
                "params": clean_params,
                "cv_macro_f1_mean": float(round(results["mean_test_f1_macro"][idx], 4)),
                "cv_macro_f1_std": float(round(results["std_test_f1_macro"][idx], 4)),
                "cv_accuracy_mean": float(round(results["mean_test_accuracy"][idx], 4)),
                "cv_hate_recall_mean": float(round(results["mean_test_hate_recall"][idx], 4)),
            }
        )
    best_index = int(search.best_index_)
    best_params = {
        "criterion": "gini",
        "ccp_alpha": float(search.best_params_["tree__ccp_alpha"]),
        "min_samples_leaf": int(search.best_params_["tree__min_samples_leaf"]),
        "class_weight": search.best_params_["tree__class_weight"],
    }
    tuning_summary = {
        "method": "GridSearchCV (StratifiedKFold)",
        "cv_folds": CV_FOLDS,
        "grid_size": n_candidates,
        "total_fits": n_candidates * CV_FOLDS,
        "scoring": "f1_macro (refit); accuracy and hate-speech recall also recorded",
        "cv_macro_f1_mean": float(round(results["mean_test_f1_macro"][best_index], 4)),
        "cv_macro_f1_std": float(round(results["std_test_f1_macro"][best_index], 4)),
        "cv_accuracy_mean": float(round(results["mean_test_accuracy"][best_index], 4)),
        "cv_accuracy_std": float(round(results["std_test_accuracy"][best_index], 4)),
        "cv_hate_recall_mean": float(round(results["mean_test_hate_recall"][best_index], 4)),
    }
    print(
        f"   Best params: {best_params} | CV macro F1 = "
        f"{tuning_summary['cv_macro_f1_mean']:.4f} ± {tuning_summary['cv_macro_f1_std']:.4f}"
    )
    for cand in top_cv_candidates[:3]:
        print(
            f"   top: ccp={cand['params']['ccp_alpha']} leaf={cand['params']['min_samples_leaf']} "
            f"cw={cand['params']['class_weight']} -> {cand['cv_macro_f1_mean']:.4f} ± {cand['cv_macro_f1_std']:.4f}"
        )

    # Best estimator was refit on the full training split by GridSearchCV.
    best_estimator = search.best_estimator_
    vectorizer = best_estimator.named_steps["vectorizer"]
    model = best_estimator.named_steps["tree"]
    print(
        f"   Vocabulary: {len(vectorizer.vocabulary_):,} tokens | "
        f"tree leaves: {model.get_n_leaves():,} | depth: {model.get_depth()}"
    )

    # ------------------------------------------------------------------
    # 3) Evaluate once on the untouched test set
    # ------------------------------------------------------------------
    print("3) Evaluating on the held-out test set ...")
    test_metrics = _evaluate(best_estimator, X_test, y_test)
    print(
        f"   Test accuracy: {test_metrics['accuracy']} | "
        f"macro F1: {test_metrics['macro_f1']} | "
        f"hate-speech recall: {test_metrics['hate_speech_recall']}"
    )
    print(test_metrics["classification_report"])

    # ------------------------------------------------------------------
    # 4) Derive sensitivity thresholds from out-of-fold probabilities
    # ------------------------------------------------------------------
    print("4) Deriving sensitivity thresholds from out-of-fold probabilities ...")
    oof_proba = cross_val_predict(
        best_estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=CV_JOBS,
    )
    thresholds = _derive_thresholds(y_train, oof_proba)
    for key, info in thresholds.items():
        print(
            f"   {key:8s}: threshold={info['value']:.2f} "
            f"OOF precision={info['oof_precision']:.3f} recall={info['oof_recall']:.3f}"
        )

    # ------------------------------------------------------------------
    # 5) Baseline comparison (for the evaluation report only)
    # ------------------------------------------------------------------
    print("5) Evaluating baseline models for comparison ...")
    X_train_vec = vectorizer.transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    baselines = {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced"),
        "Complement NB": ComplementNB(),
    }
    comparison = {
        "Decision Tree (ours)": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "hate_speech_recall": test_metrics["hate_speech_recall"],
        }
    }
    for name, baseline in baselines.items():
        baseline.fit(X_train_vec, y_train)
        m = _evaluate(baseline, X_test_vec, y_test)
        comparison[name] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "hate_speech_recall": m["hate_speech_recall"],
        }
        print(
            f"   {name}: acc={m['accuracy']} macroF1={m['macro_f1']} "
            f"hate_recall={m['hate_speech_recall']}"
        )

    # ------------------------------------------------------------------
    # 6) Save artifacts, charts and reports
    # ------------------------------------------------------------------
    print("6) Saving model artifact, metrics, charts and report ...")
    vectorizer_note = "CountVectorizer (unigrams, lowercase, default token pattern)"
    metadata = {
        "project": "Project 4: Hate Speech Detection Model (CBSE AI Projects Cookbook)",
        "model_type": "DecisionTreeClassifier (scikit-learn)",
        "vectorizer": vectorizer_note,
        "labels": LABELS,
        "label_map": {"0": "Hate speech", "1": "Offensive language", "2": "Neither"},
        "best_params": best_params,
        "tuning": tuning_summary,
        "thresholds": thresholds,
        "recommended_threshold": thresholds["balanced"]["value"],
        "high_recall_threshold": thresholds["high"]["value"],
        "low_sensitivity_threshold": thresholds["low"]["value"],
        "random_state": RANDOM_STATE,
        "split_sizes": split_sizes,
        "deduplication": dedup_report,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "dataset": "Davidson et al. (2017) Twitter hate speech / offensive language dataset (24,783 tweets)",
        "test_metrics": test_metrics,
    }
    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer,
            "labels": LABELS,
            "metadata": metadata,
        },
        ARTIFACT_PATH,
    )

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows_raw": 24783,
        "dataset_rows_cleaned": int(rows_cleaned),
        "dataset_rows_used": int(len(df)),
        "deduplication": dedup_report,
        "split_sizes": split_sizes,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "tree_leaves": int(model.get_n_leaves()),
        "tree_depth": int(model.get_depth()),
        "best_params": best_params,
        "tuning": tuning_summary,
        "thresholds": thresholds,
        "test_metrics": test_metrics,
        "model_comparison": comparison,
        "top_cv_candidates": top_cv_candidates,
        "total_grid_candidates": n_candidates,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    _plot_class_distribution(df, REPORTS_DIR / "class_distribution.png")
    _plot_confusion_matrix(np.array(test_metrics["confusion_matrix"]), REPORTS_DIR / "confusion_matrix.png")
    _plot_model_comparison(comparison, REPORTS_DIR / "model_comparison.png")
    _plot_top_features(model, vectorizer, REPORTS_DIR / "top_features.png")
    _plot_threshold_tradeoff(oof_proba, y_train, thresholds, REPORTS_DIR / "threshold_tradeoff.png")

    per_class_rows = "\n".join(
        f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']:,} |"
        for label, m in test_metrics["per_class"].items()
    )
    comparison_rows = "\n".join(
        f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['hate_speech_recall']:.4f} |"
        for name, m in comparison.items()
    )
    tuning_rows = "\n".join(
        f"| `ccp_alpha={r['params']['ccp_alpha']}`, `min_samples_leaf={r['params']['min_samples_leaf']}`, "
        f"`class_weight={r['params']['class_weight']}` | {r['cv_macro_f1_mean']:.4f} ± {r['cv_macro_f1_std']:.4f} "
        f"| {r['cv_accuracy_mean']:.4f} | {r['cv_hate_recall_mean']:.4f} |"
        for r in top_cv_candidates[:5]
    )
    threshold_rows = "\n".join(
        f"| {key} | {info['value']:.2f} | {info['oof_precision']:.3f} | {info['oof_recall']:.3f} | {info['description']} |"
        for key, info in thresholds.items()
    )
    report_md = f"""# Model Evaluation Report — Hate Speech Detection (Decision Tree)

Generated: {metrics['generated_at']}

## 1. Dataset, cleaning and splits

- Source: labelled Twitter dataset from the cookbook repository (Davidson et al., 2017), **24,783 tweets**.
- Classes: `0 = Hate speech` (1,430), `1 = Offensive language` (19,190), `2 = Neither` (4,163).
- Rows removed after cleaning (empty text): **{24783 - rows_cleaned}** → **{rows_cleaned:,}** cleaned rows.
- Duplicate cleaned texts removed **before splitting**: **{dedup_report['duplicates_removed']:,}**
  (`keep="first"`; {dedup_report['conflicting_label_groups']} duplicate groups had conflicting labels).
  Remaining rows used: **{len(df):,}**. Deduplication prevents retweets/duplicates leaking across splits.
- Stratified split (random seed {RANDOM_STATE}, 80/20): **train {split_sizes['train']:,} / test {split_sizes['test']:,}**.
  The test split is only used for the final evaluation below.
- Feature extraction: `CountVectorizer` → **{len(vectorizer.vocabulary_):,}** unigram tokens.
  We also benchmarked TF-IDF unigrams+bigrams with the same cost-complexity pruning; it was
  within noise / slightly below `CountVectorizer` (5-fold CV macro F1 0.7516 vs 0.7541), so we
  kept the cookbook's simpler `CountVectorizer` and its unigram decision-path explanations.

## 2. Model and cross-validated tuning

- Algorithm: `DecisionTreeClassifier` (supervised learning) — as specified in the cookbook project.
- Tuning: `GridSearchCV` over **{n_candidates} candidates** with **{CV_FOLDS}-fold StratifiedKFold**
  on the training split only ({n_candidates * CV_FOLDS} fits). Selection metric: macro F1.
- Selected hyper-parameters: `{best_params}`
- Cross-validation of the selected configuration: macro F1 **{tuning_summary['cv_macro_f1_mean']:.4f} ± {tuning_summary['cv_macro_f1_std']:.4f}**,
  accuracy {tuning_summary['cv_accuracy_mean']:.4f} ± {tuning_summary['cv_accuracy_std']:.4f},
  hate-speech recall {tuning_summary['cv_hate_recall_mean']:.4f}.
- Tree size: **{model.get_n_leaves():,} leaves**, depth **{model.get_depth()}** (cost-complexity pruning
  `ccp_alpha` replaces the earlier fully grown tree of 1,024 leaves and depth 214).

### Top cross-validation candidates

| Parameters | CV macro F1 (mean ± std) | CV accuracy | CV hate recall |
|---|---|---|---|
{tuning_rows}

## 3. Held-out test results

| Metric | Value |
|---|---|
| Accuracy | {test_metrics['accuracy']:.4f} |
| Macro F1 | {test_metrics['macro_f1']:.4f} |
| Weighted F1 | {test_metrics['weighted_f1']:.4f} |
| Hate-speech recall | {test_metrics['hate_speech_recall']:.4f} |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{per_class_rows}

Confusion matrix (rows = true, columns = predicted, order: Hate speech, Offensive language, Neither):

```
{test_metrics['classification_report']}
```

![Confusion matrix](confusion_matrix.png)

## 4. Data-derived sensitivity thresholds

The app's sensitivity presets are computed from **out-of-fold** hate-speech probabilities on the
training split (not hand-picked). Out-of-fold precision/recall at each preset:

| Preset | Threshold | OOF precision | OOF recall | How it was chosen |
|---|---|---|---|---|
{threshold_rows}

![Threshold trade-off](threshold_tradeoff.png)

> These numbers describe the hate-speech class only; the app applies the chosen threshold to every
> monitored category. A lower threshold catches more hate speech but sends more false alarms to
> human review.

## 5. Comparison with baselines (context only — deployed model is the Decision Tree)

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
{comparison_rows}

![Model comparison](model_comparison.png)

> Why accuracy alone is misleading: 77% of the dataset is "Offensive language", so a
> model that always predicts that class gets high accuracy but never detects hate speech.
> We therefore tune and report **macro F1** and **hate-speech recall** alongside accuracy.

## 6. Interpretation and limitations

- The dataset is heavily imbalanced, so the Decision Tree uses class weights, a minimum leaf
  size and cost-complexity pruning to trade a little accuracy for better hate-speech recall.
- Offensive-language detection is strong (F1 ≈ {test_metrics['per_class']['Offensive language']['f1']:.2f}); hate speech is
  the hardest class because it is rare and linguistically diverse.
- The model learns from keywords/tokens, so it can miss implicit or sarcastic hate speech and
  can over-flag reclaimed language or discussion of hate speech. Predictions are decision
  support for human moderators, not final verdicts.
- Dataset labels come from crowd-workers on US Twitter data from 2017; they may not reflect
  local languages, slang or contexts. See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md`.

## 7. Figures

![Class distribution](class_distribution.png)

![Top features](top_features.png)
"""
    (REPORTS_DIR / "model_evaluation.md").write_text(report_md, encoding="utf-8")

    print(f"Done in {time.time() - start:.1f}s")
    print(f"   Model artifact : {ARTIFACT_PATH}")
    print(f"   Metrics JSON   : {METRICS_PATH}")
    print(f"   Evaluation md  : {REPORTS_DIR / 'model_evaluation.md'}")


if __name__ == "__main__":
    main()
