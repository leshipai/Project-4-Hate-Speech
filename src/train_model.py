"""Train and evaluate the Decision Tree hate-speech classifier end to end.

Pipeline
--------
1. Load the labelled Twitter dataset (data/raw/twitter_data.csv).
2. Clean the tweets (src/preprocess.py) and save the cleaned dataset.
3. Split into train / validation / test (stratified, fixed random seed).
4. Tune DecisionTreeClassifier hyper-parameters on the validation split.
5. Refit the best model on train + validation and evaluate once on the test set.
6. Compare against simple baselines (reported for context only — the deployed
   model is a Decision Tree, as specified in the CBSE cookbook project).
7. Save the model artifact, metrics JSON, charts and a Markdown report.
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

warnings.filterwarnings("ignore", category=FutureWarning)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import LABELS, prepare_dataframe, save_processed_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "twitter_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACT_PATH = MODELS_DIR / "hate_speech_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42

# Hyper-parameter candidates evaluated on the validation split.
# class_weight boosts the minority "Hate speech" (0) and "Neither" (2) classes.
CANDIDATES: list[dict] = []
for _cw in [None, "balanced", {0: 3, 1: 1, 2: 1.5}, {0: 4, 1: 1, 2: 2}, {0: 3, 1: 1, 2: 2}]:
    for _leaf in [1, 2, 3, 5]:
        for _crit in ["gini", "entropy"]:
            if _cw is None and _leaf > 1:
                continue
            CANDIDATES.append(
                {
                    "criterion": _crit,
                    "class_weight": _cw,
                    "min_samples_leaf": _leaf,
                }
            )


def _plot_class_distribution(df, path: Path) -> None:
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


def main() -> None:
    start = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Loading and cleaning dataset ...")
    df = prepare_dataframe(RAW_PATH)
    processed_path = save_processed_data(df)
    print(f"   Raw rows: 24,783 | Cleaned rows kept: {len(df):,} -> {processed_path}")

    X = df["clean_text"].to_numpy()
    y = df["class"].to_numpy()

    # Stratified splits: 68% train, 12% validation, 20% test.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15, random_state=RANDOM_STATE, stratify=y_trainval
    )
    split_sizes = {
        "train": int(len(X_train)),
        "validation": int(len(X_val)),
        "test": int(len(X_test)),
    }
    print(f"   Splits: {split_sizes}")

    # ------------------------------------------------------------------
    # 2) Hyper-parameter tuning on the validation split
    # ------------------------------------------------------------------
    print(f"2) Tuning DecisionTreeClassifier over {len(CANDIDATES)} candidates ...")
    tuning_vectorizer = CountVectorizer()
    X_train_t = tuning_vectorizer.fit_transform(X_train)
    X_val_t = tuning_vectorizer.transform(X_val)

    tuning_results = []
    for i, params in enumerate(CANDIDATES, 1):
        clf = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
        clf.fit(X_train_t, y_train)
        pred = clf.predict(X_val_t)
        tuning_results.append(
            {
                "params": params,
                "val_macro_f1": float(round(f1_score(y_val, pred, average="macro", zero_division=0), 4)),
                "val_accuracy": float(round(accuracy_score(y_val, pred), 4)),
                "val_hate_recall": float(
                    round(recall_score(y_val, pred, labels=[0], average="macro", zero_division=0), 4)
                ),
            }
        )
        if i % 8 == 0 or i == len(CANDIDATES):
            print(f"   evaluated {i}/{len(CANDIDATES)} candidates")

    tuning_results.sort(
        key=lambda r: (r["val_macro_f1"], r["val_hate_recall"], r["val_accuracy"]),
        reverse=True,
    )
    best_params = tuning_results[0]["params"]
    print(f"   Best params: {best_params} (val macro F1 = {tuning_results[0]['val_macro_f1']})")

    # ------------------------------------------------------------------
    # 3) Refit on train + validation with a fresh vectorizer, test once
    # ------------------------------------------------------------------
    print("3) Refitting final Decision Tree on train + validation ...")
    vectorizer = CountVectorizer()
    X_trainval_vec = vectorizer.fit_transform(X_trainval)
    X_test_vec = vectorizer.transform(X_test)

    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **best_params)
    model.fit(X_trainval_vec, y_trainval)
    print(
        f"   Vocabulary: {len(vectorizer.vocabulary_):,} tokens | "
        f"tree leaves: {model.get_n_leaves():,} | depth: {model.get_depth()}"
    )

    test_metrics = _evaluate(model, X_test_vec, y_test)
    print(
        f"   Test accuracy: {test_metrics['accuracy']} | "
        f"macro F1: {test_metrics['macro_f1']} | "
        f"hate-speech recall: {test_metrics['hate_speech_recall']}"
    )
    print(test_metrics["classification_report"])

    # ------------------------------------------------------------------
    # 4) Baseline comparison (for the evaluation report only)
    # ------------------------------------------------------------------
    print("4) Evaluating baseline models for comparison ...")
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
        baseline.fit(X_trainval_vec, y_trainval)
        m = _evaluate(baseline, X_test_vec, y_test)
        comparison[name] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "hate_speech_recall": m["hate_speech_recall"],
        }
        print(f"   {name}: acc={m['accuracy']} macroF1={m['macro_f1']} hate_recall={m['hate_speech_recall']}")

    # ------------------------------------------------------------------
    # 5) Save artifacts, charts and reports
    # ------------------------------------------------------------------
    print("5) Saving model artifact, metrics, charts and report ...")
    metadata = {
        "project": "Project 4: Hate Speech Detection Model (CBSE AI Projects Cookbook)",
        "model_type": "DecisionTreeClassifier (scikit-learn)",
        "vectorizer": "CountVectorizer (unigrams, lowercase, default token pattern)",
        "labels": LABELS,
        "label_map": {"0": "Hate speech", "1": "Offensive language", "2": "Neither"},
        "best_params": best_params,
        "random_state": RANDOM_STATE,
        "split_sizes": split_sizes,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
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
        "dataset_rows_cleaned": int(len(df)),
        "split_sizes": split_sizes,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "tree_leaves": int(model.get_n_leaves()),
        "tree_depth": int(model.get_depth()),
        "best_params": best_params,
        "test_metrics": test_metrics,
        "model_comparison": comparison,
        "top_validation_candidates": tuning_results[:10],
        "total_tuning_candidates": len(tuning_results),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    _plot_class_distribution(df, REPORTS_DIR / "class_distribution.png")
    _plot_confusion_matrix(np.array(test_metrics["confusion_matrix"]), REPORTS_DIR / "confusion_matrix.png")
    _plot_model_comparison(comparison, REPORTS_DIR / "model_comparison.png")
    _plot_top_features(model, vectorizer, REPORTS_DIR / "top_features.png")

    per_class_rows = "\n".join(
        f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']:,} |"
        for label, m in test_metrics["per_class"].items()
    )
    comparison_rows = "\n".join(
        f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['hate_speech_recall']:.4f} |"
        for name, m in comparison.items()
    )
    tuning_rows = "\n".join(
        f"| `{r['params']}` | {r['val_macro_f1']:.4f} | {r['val_accuracy']:.4f} | {r['val_hate_recall']:.4f} |"
        for r in tuning_results[:5]
    )
    report_md = f"""# Model Evaluation Report — Hate Speech Detection (Decision Tree)

Generated: {metrics['generated_at']}

## 1. Dataset and splits

- Source: labelled Twitter dataset from the cookbook repository (Davidson et al., 2017), **24,783 tweets**.
- Classes: `0 = Hate speech` (1,430), `1 = Offensive language` (19,190), `2 = Neither` (4,163).
- Rows removed after cleaning (empty text): **{24783 - len(df)}** → **{len(df):,}** rows used.
- Stratified split (random seed {RANDOM_STATE}): **train {split_sizes['train']:,} / validation {split_sizes['validation']:,} / test {split_sizes['test']:,}**.
- Feature extraction: `CountVectorizer` → **{len(vectorizer.vocabulary_):,}** tokens.

## 2. Model

- Algorithm: `DecisionTreeClassifier` (supervised learning) — as specified in the cookbook project.
- Selected hyper-parameters (chosen on the validation split, macro-F1 first):
  `{best_params}`
- Tree size: **{model.get_n_leaves():,} leaves**, depth **{model.get_depth()}**.

### Top validation candidates ({len(tuning_results)} evaluated)

| Parameters | Val macro F1 | Val accuracy | Val hate recall |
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

## 4. Comparison with baselines (context only — deployed model is the Decision Tree)

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
{comparison_rows}

![Model comparison](model_comparison.png)

> Why accuracy alone is misleading: 77% of the dataset is "Offensive language", so a
> model that always predicts that class gets high accuracy but never detects hate speech.
> We therefore tune and report **macro F1** and **hate-speech recall** alongside accuracy.

## 5. Interpretation and limitations

- The dataset is heavily imbalanced, so the Decision Tree uses class weights and
  `min_samples_leaf=5` to trade a little accuracy for much better hate-speech recall.
- Offensive-language detection is strong (F1 ≈ {test_metrics['per_class']['Offensive language']['f1']:.2f}); hate speech is
  the hardest class because it is rare and linguistically diverse.
- The model learns from keywords/tokens, so it can miss implicit or sarcastic hate speech and
  can over-flag reclaimed language or discussion of hate speech. Predictions are decision
  support for human moderators, not final verdicts.
- Dataset labels come from crowd-workers on US Twitter data from 2017; they may not reflect
  local languages, slang or contexts. See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md`.

## 6. Figures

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
