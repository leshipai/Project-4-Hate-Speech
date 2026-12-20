# Model Card — Decision Tree Hate Speech Detector

## 1. Model details

| Field | Value |
|---|---|
| Type | Supervised learning — multi-class text classification |
| Algorithm | `sklearn.tree.DecisionTreeClassifier` (as specified in the cookbook project) |
| Features | `CountVectorizer` unigrams, 17,429 tokens, lowercase |
| Classes | `0 = Hate speech`, `1 = Offensive language`, `2 = Neither` |
| Hyper-parameters | `criterion='gini'`, `min_samples_leaf=5`, `class_weight={0: 3, 1: 1, 2: 1.5}`, `random_state=42` |
| Tree size | 1,024 leaves, depth 214 |
| Artifact | `models/hate_speech_model.joblib` (model + vectorizer + metadata) |
| Training data | 24,780 cleaned tweets; refit on 19,824 train+validation rows |
| Selection | 34 hyper-parameter candidates compared on a 2,974-row validation split (macro F1 first, then hate recall) |
| Environment | Python 3.13, scikit-learn 1.10, pandas 3.1, numpy 2.2 |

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

## 3. Performance (held-out test set, n = 4,956)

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

Confusion matrix (rows = true, columns = predicted, order Hate / Offensive / Neither):

|  | Pred Hate | Pred Offensive | Pred Neither |
|---|---|---|---|
| **True Hate** | 143 | 126 | 17 |
| **True Offensive** | 209 | 3,517 | 112 |
| **True Neither** | 31 | 30 | 771 |

Comparison on the same test split (context only; the deployed model is the Decision Tree):

| Model | Accuracy | Macro F1 | Weighted F1 | Hate-speech recall |
|---|---|---|---|---|
| Decision Tree (ours) | 0.8941 | **0.7514** | 0.8994 | 0.5000 |
| Logistic Regression | 0.8682 | 0.7316 | 0.8816 | 0.5734 |
| Linear SVM | 0.8820 | 0.7200 | 0.8851 | 0.4126 |
| Complement NB | 0.8723 | 0.6632 | 0.8653 | 0.2203 |
| Dummy (majority class) | 0.7744 | 0.2910 | 0.6760 | 0.0000 |

## 4. How predictions are turned into alerts

- The model outputs class probabilities from the leaf class distribution.
- In the prototype, a post is **flagged** when the probability of a monitored category is
  ≥ the user's threshold (default 0.50; presets 0.70 low / 0.50 balanced / 0.30 high
  sensitivity). Hate speech → high severity; offensive language → medium severity.
- Settings can disable either category, blur flagged text and toggle alert sound.
- **Explanation:** the tokens tested on the Decision Tree's decision path that are present in
  the input are shown as "Decision-path words". This is a simplified explanation, not a causal
  attribution.

## 5. Limitations and risks

1. **Keyword dependence / distribution shift:** the tree splits on dataset tokens. Hand-written
   indirect hate speech (e.g., "Those people are a disease and should die") is often predicted
   "Neither". In our probe of 15 polite/indirect hate sentences, only 1 was flagged.
2. **False positives:** profanity and reclaimed language can be predicted as hate speech
   (e.g., "This is fucking bullshit, I am so pissed off." → Hate speech 0.55).
3. **Low hate-speech precision (0.37):** roughly 2 in 3 hate-speech alerts are false positives;
   this is why human review and the feedback loop are mandatory.
4. **Dataset bias:** 2017 US Twitter data; known racial/dialect bias in this benchmark.
5. **Probability quality:** Decision Tree probabilities are coarse; only ~27% of test
   predictions are non-binary, so threshold tuning has limited granularity.
6. **No context:** cannot see thread context, images, emojis removed as punctuation, or tone.
7. **Adversarial evasion:** spelling variations, spaces/leetspeak or new slang easily evade a
   bag-of-words tree.

## 6. Mitigations in the prototype

- Human-in-the-loop review queue with explicit moderation actions and audit history.
- Blur flagged content by default; educational resources and reporting guidance.
- Feedback capture (correct/incorrect + comment) and agreement-rate tracking to monitor drift.
- Transparent disclaimer on every page; local-only data storage.
- Tunable sensitivity so users can trade recall for precision.

## 7. Retraining and monitoring

- Retrain with `python src/train_model.py` after updating `data/raw/twitter_data.csv`.
- Future work: add local-language data, contextual embeddings/transformers, probability
  calibration, fairness evaluation across dialects, and periodic re-evaluation using reviewer
  feedback.
