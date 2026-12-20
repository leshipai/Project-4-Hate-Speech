# Model Evaluation Report — Hate Speech Detection (Decision Tree)

Generated: 2026-12-20T19:07:18.146149+00:00

## 1. Dataset, cleaning and splits

- Source: labelled Twitter dataset from the cookbook repository (Davidson et al., 2017), **24,783 tweets**.
- Classes: `0 = Hate speech` (1,430), `1 = Offensive language` (19,190), `2 = Neither` (4,163).
- Rows removed after cleaning (empty text): **5** → **24,778** cleaned rows.
- Duplicate cleaned texts removed **before splitting**: **972**
  (`keep="first"`; 42 duplicate groups had conflicting labels).
  Remaining rows used: **23,806**. Deduplication prevents retweets/duplicates leaking across splits.
- Stratified split (random seed 42, 80/20): **train 19,044 / test 4,762**.
  The test split is only used for the final evaluation below.
- Feature extraction: `CountVectorizer` → **17,282** unigram tokens.
  We also benchmarked TF-IDF unigrams+bigrams with the same cost-complexity pruning; it was
  within noise / slightly below `CountVectorizer` (5-fold CV macro F1 0.7516 vs 0.7541), so we
  kept the cookbook's simpler `CountVectorizer` and its unigram decision-path explanations.

## 2. Model and cross-validated tuning

- Algorithm: `DecisionTreeClassifier` (supervised learning) — as specified in the cookbook project.
- Tuning: `GridSearchCV` over **18 candidates** with **5-fold StratifiedKFold**
  on the training split only (90 fits). Selection metric: macro F1.
- Selected hyper-parameters: `{'criterion': 'gini', 'ccp_alpha': 0.0005, 'min_samples_leaf': 3, 'class_weight': {0: 3, 1: 1, 2: 1.5}}`
- Cross-validation of the selected configuration: macro F1 **0.7427 ± 0.0100**,
  accuracy 0.8920 ± 0.0041,
  hate-speech recall 0.4637.
- Tree size: **65 leaves**, depth **57** (cost-complexity pruning
  `ccp_alpha` replaces the earlier fully grown tree of 1,024 leaves and depth 214).

### Top cross-validation candidates

| Parameters | CV macro F1 (mean ± std) | CV accuracy | CV hate recall |
|---|---|---|---|
| `ccp_alpha=0.0005`, `min_samples_leaf=3`, `class_weight={0: 3, 1: 1, 2: 1.5}` | 0.7427 ± 0.0100 | 0.8920 | 0.4637 |
| `ccp_alpha=0.0005`, `min_samples_leaf=5`, `class_weight={0: 3, 1: 1, 2: 1.5}` | 0.7410 ± 0.0098 | 0.8921 | 0.4527 |
| `ccp_alpha=0.0005`, `min_samples_leaf=10`, `class_weight={0: 3, 1: 1, 2: 1.5}` | 0.7364 ± 0.0088 | 0.8911 | 0.4353 |
| `ccp_alpha=0.001`, `min_samples_leaf=3`, `class_weight={0: 3, 1: 1, 2: 1.5}` | 0.7360 ± 0.0091 | 0.8908 | 0.4261 |
| `ccp_alpha=0.001`, `min_samples_leaf=5`, `class_weight={0: 3, 1: 1, 2: 1.5}` | 0.7360 ± 0.0091 | 0.8908 | 0.4261 |

## 3. Held-out test results

| Metric | Value |
|---|---|
| Accuracy | 0.8975 |
| Macro F1 | 0.7604 |
| Weighted F1 | 0.8997 |
| Hate-speech recall | 0.5018 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Hate speech | 0.458 | 0.502 | 0.479 | 273 |
| Offensive language | 0.958 | 0.921 | 0.939 | 3,680 |
| Neither | 0.809 | 0.926 | 0.863 | 809 |

Confusion matrix (rows = true, columns = predicted, order: Hate speech, Offensive language, Neither):

```
                    precision    recall  f1-score   support

       Hate speech     0.4582    0.5018    0.4790       273
Offensive language     0.9579    0.9207    0.9389      3680
           Neither     0.8089    0.9258    0.8634       809

          accuracy                         0.8975      4762
         macro avg     0.7416    0.7828    0.7604      4762
      weighted avg     0.9039    0.8975    0.8997      4762

```

![Confusion matrix](confusion_matrix.png)

## 4. Data-derived sensitivity thresholds

The app's sensitivity presets are computed from **out-of-fold** hate-speech probabilities on the
training split (not hand-picked). Out-of-fold precision/recall at each preset:

| Preset | Threshold | OOF precision | OOF recall | How it was chosen |
|---|---|---|---|---|
| low | 0.67 | 0.450 | 0.311 | Low sensitivity: highest threshold that still catches >=30% of hate speech on out-of-fold validation predictions. |
| balanced | 0.52 | 0.421 | 0.428 | Balanced: threshold that maximises hate-speech F1 on out-of-fold predictions. |
| high | 0.18 | 0.223 | 0.648 | High sensitivity: highest threshold that still catches >=65% of hate speech on out-of-fold validation predictions. |

![Threshold trade-off](threshold_tradeoff.png)

> These numbers describe the hate-speech class only; the app applies the chosen threshold to every
> monitored category. A lower threshold catches more hate speech but sends more false alarms to
> human review.

## 5. Comparison with baselines (context only — deployed model is the Decision Tree)

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
| Decision Tree (ours) | 0.8975 | 0.7604 | 0.8997 | 0.5018 |
| Dummy (majority) | 0.7728 | 0.2906 | 0.6737 | 0.0000 |
| Logistic Regression | 0.8633 | 0.7241 | 0.8747 | 0.5568 |
| Linear SVM | 0.8772 | 0.7213 | 0.8803 | 0.4469 |
| Complement NB | 0.8744 | 0.6678 | 0.8675 | 0.2234 |

![Model comparison](model_comparison.png)

> Why accuracy alone is misleading: 77% of the dataset is "Offensive language", so a
> model that always predicts that class gets high accuracy but never detects hate speech.
> We therefore tune and report **macro F1** and **hate-speech recall** alongside accuracy.

## 6. Interpretation and limitations

- The dataset is heavily imbalanced, so the Decision Tree uses class weights, a minimum leaf
  size and cost-complexity pruning to trade a little accuracy for better hate-speech recall.
- Offensive-language detection is strong (F1 ≈ 0.94); hate speech is
  the hardest class because it is rare and linguistically diverse.
- The model learns from keywords/tokens, so it can miss implicit or sarcastic hate speech and
  can over-flag reclaimed language or discussion of hate speech. Predictions are decision
  support for human moderators, not final verdicts.
- Dataset labels come from crowd-workers on US Twitter data from 2017; they may not reflect
  local languages, slang or contexts. See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md`.

## 7. Figures

![Class distribution](class_distribution.png)

![Top features](top_features.png)
