# Testing & User Feedback Report

## 1. Testing strategy

| Level | What was tested | Method | Result |
|---|---|---|---|
| Unit | Cleaning, contractions/negations, leetspeak/repeats, label mapping, deduplication | `pytest tests/test_preprocess.py` | 19/19 passed |
| Model | Metrics quality gate, artifact metadata/versions, corrupt-artifact loader errors, thresholds/presets, predictions, empty text, CLI default threshold, batch | `pytest tests/test_model.py` | 12/12 passed |
| Integration | Every API endpoint and user flow with a temporary SQLite DB | `pytest tests/test_app.py` | 12/12 passed |
| End-to-end UI | Real browser walkthrough of all tabs | Headless Chromium (CDP) against `http://127.0.0.1:5055` with a fresh DB | All flows worked, 0 console errors |
| Model quality | Held-out test set (4,762 tweets) | `src/train_model.py` | Acc 0.8975 · Macro F1 0.7604 · Hate recall 0.5018 |

Full test output: `reports/pytest_output.txt` (43 passed).

**Recovery check (manual):** with `models/hate_speech_model.joblib` overwritten by a corrupt
file, instantiating `HateSpeechDetector` from outside the project directory logged the load
error, ran `src/train_model.py` automatically, reloaded the artifact and returned the same
data-derived presets and predictions (247 s; log in `reports/auto_retrain_check.txt`). All
metrics, split sizes, thresholds and tree sizes were identical to the backup artifact. Setting
`HATESPEECH_AUTO_RETRAIN=0` (or `allow_retrain=False`) raises `ModelLoadError` instead —
covered by unit tests.

### End-to-end browser walkthrough (internal pilot)

| Step | Action | Observed result |
|---|---|---|
| 1 | Open dashboard | Loads with stats, analyser, recent activity, data-derived default threshold 0.52; no console errors |
| 2 | Analyse "Go kill yourself, nobody wants you here." | **Hate speech 65%**, flagged high severity, alert created, review item queued, signal token `kill` shown |
| 3 | Start Live Monitor and let the full feed play | 12 posts processed → **6 flagged** (2 hate high, 4 offensive medium) and 6 not flagged; flagged text blurred until "Reveal text" clicked; session summary updates live |
| 4 | Alerts tab | **7 alerts** listed (6 live + 1 manual): 2 high hate, 5 medium offensive, all `new`; each has Acknowledge / Dismiss / Open review queue |
| 5 | Review Queue | Chose "AI prediction is correct", action "Remove content", note "Threat — escalated to school safeguarding lead." → saved in Decision history; pending review badge 7 → 6 |
| 6 | Feedback | Feedback box (👍 Correct / 👎 Incorrect + optional comment) shown under every analysis; feedback API flow verified by automated tests |
| 7 | Reports | Created "Weekly hate-speech summary — Class XI AI project" with attached statistics; appeared under Saved reports with Markdown/JSON export links |
| 8 | Settings | Presets rendered as Low 0.67 / Balanced 0.52 / High 0.18 with OOF precision/recall summary; selected **High sensitivity (0.18)**, saved → confirmation shown, `/api/settings` returned 0.18 |
| 9 | Learn | 6 educational resource cards rendered |

Screenshots from the walkthrough are in `docs/screenshots/` and embedded in `README.md`.

### Test users / data used

- **Internal pilot (completed):** team/developer self-test using the curated 12-post feed and
  hand-written probes. The goal was to catch functional defects and obvious UX issues before
  involving external users.
- **Representative users for the next round (planned):** 3–5 students aged 15–18 who use social
  media daily (the cookbook's stated stakeholder group), plus one teacher/moderator. Test data:
  a mix of neutral school-related posts, mild profanity, direct hate speech and borderline
  sarcasm/reclaimed language, reviewed by the tester for expected labels.

### Observation notes from the internal pilot

1. **Model limitation discovered during testing:** with the pruned tree (65 leaves), many
   hand-written indirect hate sentences are predicted **Neither** — for example "Those people
   are a disease and should die." and "Women are inferior to men and should stay at home." In
   an earlier probe with a larger unpruned tree, 14 of 15 polite/indirect hate sentences were
   missed. The model relies on vocabulary seen in the 2017 Twitter training data. This is the
   most important finding for users: the tool is a *first-pass filter*, not an authority.
2. **Demo feed realism:** the curated feed was tuned so the threshold setting is visible:
   - **Balanced default (0.52):** flags 6/12 posts — 2 hate speech (65%, high) and 4 offensive
     language (68–80%, medium).
   - **High sensitivity (0.18):** flags 7/12 — the borderline Dalmatian post is predicted Hate
     speech at **47%** and is flagged only at this preset (and some offensive posts with
     19–32% hate probability escalate to high severity).
   - **Low sensitivity (0.67):** flags 4/12 — the two hate posts at 65% are *below* 0.67 and
     drop out, leaving only four offensive posts.
3. **Content exposure:** without blurring, flagged slurs/profanity appear immediately in the
   feed. Blur-by-default was kept and the "Reveal text" button was added to feed, alerts and
   recent activity.
4. **Clarity of "why":** users wanted to know why a post was flagged. The Decision Tree's
   decision-path tokens ("Signals: kill", "shit", "fuck", "white") are surfaced on the analyser
   result, feed cards, alerts and review cards.
5. **Alert fatigue:** an early build refreshed alerts only on tab switch. Polling/refresh after
   each analysis and stream tick keeps the badge and dashboard counts live.
6. **Threshold behaviour:** presets are now computed from out-of-fold hate-speech probabilities
   on the training split (low 0.67, balanced 0.52, high 0.18) and stored in the model artifact;
   the Settings page shows the OOF precision/recall for each. The borderline Dalmatian post is
   used in automated tests (not flagged at 0.52, flagged at 0.18 or a manual 0.3).

### Model iteration tested during quality work

- **Preprocessing fixes only:** corrected contraction/negation loss, leetspeak and repeated
  letters (`"You can't be serious"` previously cleaned to `""`). Score effect alone was
  negligible (5-fold CV macro F1 0.7532 fixed vs 0.7541 before, within noise) — kept as
  correctness fixes.
- **Deduplication before splitting:** 972 duplicate cleaned texts removed (42 conflicting-label
  groups); removes train/test leakage rather than chasing a score gain.
- **Pruning:** adding `ccp_alpha` cost-complexity pruning was the real modelling gain, shrinking
  the tree from 1,024 leaves / depth 214 to 65 leaves / depth 57 (CV macro F1 0.7415 → 0.7541
  in the pruning comparison; final 5-fold CV 0.7427 ± 0.0100 on the deduplicated split).
- **TF-IDF unigrams+bigrams:** tested with the same pruning and **not adopted** — CV macro F1
  0.7516 vs 0.7541 for `CountVectorizer` (within noise/slightly below).

### Feedback form used with testers

1. What were you thinking as you used this tool?
2. How did this solution make you feel?
3. What confused you?
4. What surprised you?
5. What do you wish the tool would do? Why?
6. Did the prediction explanation help you understand the result? (Yes / Somewhat / No)
7. Would you trust this tool to flag content for a human moderator? Why / why not?

### Refinements — now vs later

**Acted on now (prototype v2):**
- Deduplicate cleaned data before splitting; retrain with 5-fold CV tuning and cost-complexity
  pruning (65 leaves) — test accuracy 0.8941 → **0.8975**, macro F1 0.7514 → **0.7604**,
  hate recall 0.5000 → **0.5018** on a cleaner 4,762-row test split.
- Data-derived sensitivity presets (0.67 / 0.52 / 0.18) instead of fixed 0.70/0.50/0.30, shown
  with OOF precision/recall in Settings and shared by the app and CLI via model metadata.
- Self-healing model loader: clear errors for missing/corrupt artifacts, scikit-learn version
  warning, and one automatic retrain when the artifact is unreadable.
- Pinned dependencies, CI on Python 3.12/3.13 that trains a fresh model before running pytest.
- Blur flagged content by default with reveal control.
- Live-updating alert badge and dashboard statistics.
- Decision-path signal chips to explain predictions.
- Clear educational notice that the Live Monitor is a simulation and not connected to real accounts.
- Edge-case handling: empty text after cleaning → neutral, no alert; input length validation.
- Persisted settings, reviews, feedback, reports and audit history in SQLite.

**Recommended for later (future scope):**
- Add local-language (Hindi, Hinglish) and code-mixed training data.
- Replace/augment bag-of-words Decision Tree with contextual models (e.g., transformer) and
  probability calibration; compare fairness metrics across dialects.
- Real platform API integration with authentication and rate limits (with privacy safeguards).
- Multi-user accounts, roles (admin/moderator), and a moderation audit dashboard.
- Active learning loop: reviewer feedback re-labels uncertain examples for periodic retraining.
- User testing with 3–5 external students and a teacher using the feedback form above.
