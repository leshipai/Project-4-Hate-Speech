# Model Card — Decision Tree Hate Speech Detector

## 1. Model details

| Field | Value |
|---|---|
| Type | Supervised learning — multi-class text classification |
| Algorithm | `sklearn.tree.DecisionTreeClassifier` (as specified in the cookbook project) |
| Features | `CountVectorizer` unigrams, 17,282 tokens, lowercase |
| Classes | `0 = Hate speech`, `1 = Offensive language`, `2 = Neither` |
| Hyper-parameters | `criterion='gini'`, `ccp_alpha=0.0005`, `min_samples_leaf=3`, `class_weight={0: 3, 1: 1, 2: 1.5}`, `random_state=42` |
| Tree size | **65 leaves**, depth **57** (cost-complexity pruned; earlier unpruned tree was 1,024 leaves / depth 214) |
| Artifact | `models/hate_speech_model.joblib` (model + vectorizer + metadata) |
| Training data | 23,806 unique cleaned tweets after deduplication (24,783 raw → 24,778 cleaned → 972 duplicate cleaned texts removed); refit on 19,044 training rows |
| Held-out test | 4,762 rows, stratified 80/20 split, seed 42, evaluated once |
| Selection | `GridSearchCV` over 18 candidates × 5-fold `StratifiedKFold` on the training split only (90 fits), macro F1; test set untouched during tuning |
| Sensitivity presets | Data-derived out-of-fold hate-speech thresholds stored in metadata: low 0.67 / balanced 0.52 / high 0.18 |
| Environment | Python 3.13.5, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1 |

## 2. Intended use

- Educational CBSE Class XI–XII AI project demonstrating a complete ML lifecycle and an
  AI-assisted moderation workflow.
- Decision support: flag potentially hateful/offensive posts for **human review** in the
  SafeSpeak prototype.
- Exploring model behaviour, class imbalance, thresholds and feedback loops in a classroom.

### Out of scope

- Fully automated takedowns, account bans or legal decisions without human review.
- Production moderation of real social platforms, languages other than English, or image/audio.
- Assessing intent, sarcasm, reclaimed language or context outside the text.
- Any use that profiles or surveils individuals.

## 3. Performance (held-out test set, n = 4,762)

| Metric | Value |
|---|---|
| Accuracy | **0.8975** |
| Macro F1 | **0.7604** |
| Weighted F1 | **0.8997** |
| Hate-speech recall | **0.5018** |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Hate speech | 0.458 | 0.502 | 0.479 | 273 |
| Offensive language | 0.958 | 0.921 | 0.939 | 3,680 |
| Neither | 0.809 | 0.926 | 0.863 | 809 |

Cross-validation on the training split (selected configuration, 5 folds):
macro F1 **0.7427 ± 0.0100**, accuracy 0.8920 ± 0.0041, hate-speech recall 0.4637.

Confusion matrix (rows = true, columns = predicted, order Hate / Offensive / Neither):

|  | Pred Hate | Pred Offensive | Pred Neither |
|---|---|---|---|
| **True Hate** | 137 | 112 | 24 |
| **True Offensive** | 139 | 3,388 | 153 |
| **True Neither** | 23 | 37 | 749 |

Comparison on the same test split (context only; the deployed model is the Decision Tree):

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
| Decision Tree (ours) | **0.8975** | **0.7604** | **0.8997** | 0.5018 |
| Logistic Regression | 0.8633 | 0.7241 | 0.8747 | **0.5568** |
| Linear SVM | 0.8772 | 0.7213 | 0.8803 | 0.4469 |
| Complement NB | 0.8744 | 0.6678 | 0.8675 | 0.2234 |
| Dummy (majority class) | 0.7728 | 0.2906 | 0.6737 | 0.0000 |

## 4. How predictions are turned into alerts

- The model outputs class probabilities from the leaf class distribution.
- The sensitivity presets are **derived from out-of-fold hate-speech probabilities on the
  training split** (not hand-picked): low sensitivity 0.67, balanced 0.52, high sensitivity
  0.18. The app default is the balanced preset. Out-of-fold precision/recall for hate speech
  at each preset:

  | Preset | Threshold | OOF precision | OOF recall |
  |---|---|---|---|
  | Low sensitivity | 0.67 | 0.45 | 0.31 |
  | Balanced | 0.52 | 0.42 | 0.43 |
  | High sensitivity | 0.18 | 0.22 | 0.65 |

- In the prototype, a post is **flagged** when the probability of a monitored category is
  ≥ the user's threshold. Hate speech → high severity; offensive language → medium severity.
  At the high-sensitivity preset (0.18), some offensive posts with hate probability around
  0.19–0.32 also cross the hate threshold and escalate to high severity.
- Settings can disable either category, move the threshold slider (0.05–0.95), blur flagged
  text and toggle alert sound. The presets are read from the artifact metadata so app and CLI
  stay in sync.
- **Explanation:** the tokens tested on the Decision Tree's decision path that are present in
  the input are shown as "Decision-path words". This is a simplified explanation, not a causal
  attribution.

## 5. Limitations and risks

1. **Keyword dependence / leaf collapse:** the pruned tree has only 65 leaves for 17,282
   possible tokens, so many unseen word combinations fall into a catch-all Neither leaf
   (≈6% hate / 8% offensive / 86% Neither). Hand-written indirect hate speech (e.g., "Those
   people are a disease and should die.") is predicted Neither. In an earlier probe with a
   larger unpruned tree, 14 of 15 polite/indirect hand-written hate sentences were missed.
2. **False positives / coarse escalation:** profanity and reclaimed language can be flagged as
   offensive, and hate-speech precision is only **0.46** — more than half of hate-speech test
   flags are false positives. At the high-sensitivity preset, some offensive posts are also
   labelled high severity.
3. **Dataset bias:** 2017 US Twitter data; known racial/dialect bias in this benchmark
   (Davidson et al., 2017).
4. **Probability quality:** Decision Tree probabilities are coarse leaf class frequencies; only
   53 distinct hate-speech probabilities occur across the 4,762 test rows, so threshold tuning
   has limited granularity.
5. **No context:** cannot see thread context, images, tone, or emojis (removed as punctuation).
6. **Adversarial evasion:** new spelling variations, spacing, leetspeak and new slang easily
   evade a bag-of-words tree.

## 6. Mitigations in the prototype

- Human-in-the-loop review queue with explicit moderation actions and audit history.
- Blur flagged content by default; educational resources and reporting guidance.
- Feedback capture (correct/incorrect + comment) and agreement-rate tracking to monitor drift.
- Transparent disclaimer on every page; local-only data storage.
- Tunable, data-derived sensitivity presets so users can trade recall for precision.
- Loader checks the artifact for corruption and scikit-learn version mismatch (warns), and
  retrains once automatically if the model is missing or unreadable.

## 7. Retraining and monitoring

- Retrain with `python src/train_model.py` after updating `data/raw/twitter_data.csv`.
- The test split is never reused for tuning; if the model is retrained, keep a fresh held-out
  test set for an unbiased estimate.
- Future work: add local-language data, contextual embeddings/transformers, probability
  calibration, fairness evaluation across dialects, and periodic re-evaluation using reviewer
  feedback.
