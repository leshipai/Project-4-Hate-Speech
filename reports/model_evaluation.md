# Model Evaluation Report — Hate Speech Detection (Decision Tree)

Generated: 2026-12-20T08:03:03.875625+00:00

## 1. Dataset and splits

- Source: labelled Twitter dataset from the cookbook repository (Davidson et al., 2017), **24,783 tweets**.
- Classes: `0 = Hate speech` (1,430), `1 = Offensive language` (19,190), `2 = Neither` (4,163).
- Rows removed after cleaning (empty text): **3** → **24,780** rows used.
- Stratified split (random seed 42): **train 16,850 / validation 2,974 / test 4,956**.
- Feature extraction: `CountVectorizer` → **17,429** tokens.

## 2. Model

- Algorithm: `DecisionTreeClassifier` (supervised learning) — as specified in the cookbook project.
- Selected hyper-parameters (chosen on the validation split, macro-F1 first):
  `{'criterion': 'gini', 'class_weight': {0: 3, 1: 1, 2: 1.5}, 'min_samples_leaf': 5}`
- Tree size: **1,024 leaves**, depth **214**.

### Top validation candidates (34 evaluated)

| Parameters | Val macro F1 | Val accuracy | Val hate recall |
|---|---|---|---|
| `{'criterion': 'gini', 'class_weight': {0: 3, 1: 1, 2: 1.5}, 'min_samples_leaf': 5}` | 0.7493 | 0.8867 | 0.5465 |
| `{'criterion': 'entropy', 'class_weight': {0: 3, 1: 1, 2: 2}, 'min_samples_leaf': 5}` | 0.7474 | 0.8850 | 0.5407 |
| `{'criterion': 'gini', 'class_weight': {0: 3, 1: 1, 2: 2}, 'min_samples_leaf': 5}` | 0.7454 | 0.8847 | 0.5349 |
| `{'criterion': 'entropy', 'class_weight': {0: 3, 1: 1, 2: 1.5}, 'min_samples_leaf': 5}` | 0.7443 | 0.8830 | 0.5407 |
| `{'criterion': 'entropy', 'class_weight': {0: 3, 1: 1, 2: 2}, 'min_samples_leaf': 1}` | 0.7345 | 0.8840 | 0.4709 |

## 3. Held-out test results

| Metric | Value |
|---|---|
| Accuracy | 0.8941 |
| Macro F1 | 0.7514 |
| Weighted F1 | 0.8994 |
| Hate-speech recall | 0.5000 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Hate speech | 0.373 | 0.500 | 0.427 | 286 |
| Offensive language | 0.958 | 0.916 | 0.936 | 3,838 |
| Neither | 0.857 | 0.927 | 0.890 | 832 |

Confusion matrix (rows = true, columns = predicted, order: Hate speech, Offensive language, Neither):

```
                    precision    recall  f1-score   support

       Hate speech     0.3734    0.5000    0.4275       286
Offensive language     0.9575    0.9164    0.9365      3838
           Neither     0.8567    0.9267    0.8903       832

          accuracy                         0.8941      4956
         macro avg     0.7292    0.7810    0.7514      4956
      weighted avg     0.9069    0.8941    0.8994      4956

```

![Confusion matrix](confusion_matrix.png)

## 4. Comparison with baselines (context only — deployed model is the Decision Tree)

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
| Decision Tree (ours) | 0.8941 | 0.7514 | 0.8994 | 0.5000 |
| Dummy (majority) | 0.7744 | 0.2910 | 0.6760 | 0.0000 |
| Logistic Regression | 0.8682 | 0.7316 | 0.8816 | 0.5734 |
| Linear SVM | 0.8820 | 0.7200 | 0.8851 | 0.4126 |
| Complement NB | 0.8723 | 0.6632 | 0.8653 | 0.2203 |

![Model comparison](model_comparison.png)

> Why accuracy alone is misleading: 77% of the dataset is "Offensive language", so a
> model that always predicts that class gets high accuracy but never detects hate speech.
> We therefore tune and report **macro F1** and **hate-speech recall** alongside accuracy.

## 5. Interpretation and limitations

- The dataset is heavily imbalanced, so the Decision Tree uses class weights and
  `min_samples_leaf=5` to trade a little accuracy for much better hate-speech recall.
- Offensive-language detection is strong (F1 ≈ 0.94); hate speech is
  the hardest class because it is rare and linguistically diverse.
- The model learns from keywords/tokens, so it can miss implicit or sarcastic hate speech and
  can over-flag reclaimed language or discussion of hate speech. Predictions are decision
  support for human moderators, not final verdicts.
- Dataset labels come from crowd-workers on US Twitter data from 2017; they may not reflect
  local languages, slang or contexts. See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md`.

## 6. Figures

![Class distribution](class_distribution.png)

![Top features](top_features.png)
