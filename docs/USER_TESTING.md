# Testing & User Feedback Report

## 1. Testing strategy

| Level | What was tested | Method | Result |
|---|---|---|---|
| Unit | Preprocessing, label mapping, cleaning edge cases | `pytest tests/test_preprocess.py` | 5/5 passed |
| Model | Metrics quality gate, neutral/hate/offensive predictions, thresholds, settings, empty text, batch | `pytest tests/test_model.py` | 7/7 passed |
| Integration | Every API endpoint and user flow with a temporary SQLite DB | `pytest tests/test_app.py` | 12/12 passed |
| End-to-end UI | Real browser walkthrough of all tabs | In-app browser (Chromium) against `http://127.0.0.1:5055` | All flows worked, 0 console errors |
| Model quality | Held-out test set (4,956 tweets) | `src/train_model.py` | Acc 0.8941 · Macro F1 0.7514 · Hate recall 0.50 |

Full test output: `reports/pytest_output.txt` (24 passed in ~10 s).

### End-to-end browser walkthrough (internal pilot)

| Step | Action | Observed result |
|---|---|---|
| 1 | Open dashboard | Loads with stats, analyser, recent activity; no console errors |
| 2 | Analyse "Go kill yourself, nobody wants you here." | **Hate speech 83%**, flagged high severity, alert created, review item queued, signal token `kill` shown |
| 3 | Start Live Monitor | Streamed 4 posts: 2 flagged (1 hate high, 1 offensive medium), 2 neutral; toast + alert badge updated; flagged text blurred until "Reveal text" clicked |
| 4 | Alerts tab | 3 alerts listed; acknowledging the first changed status to `acknowledged` and badge 3 → 2 |
| 5 | Review Queue | Chose "AI prediction is correct", action "Remove content", note saved; pending badge 3 → 2; decision appeared in history; alert became `reviewed` |
| 6 | Feedback | 👍 Correct on analyser result saved and appeared in Feedback tab |
| 7 | Reports | Created "Weekly hate-speech summary"; saved with Markdown/JSON export links; export includes summary statistics |
| 8 | Settings | Selected "High sensitivity" (0.30), saved; `/api/settings` returned threshold 0.3; borderline hate post then flags |
| 9 | Learn | 6 educational resource cards rendered |

### Test users / data used

- **Internal pilot (completed):** team/developer self-test using the curated 12-post feed and
  hand-written probes. The goal was to catch functional defects and obvious UX issues before
  involving external users.
- **Representative users for the next round (planned):** 3–5 students aged 15–18 who use social
  media daily (the cookbook's stated stakeholder group), plus one teacher/moderator. Test data:
  a mix of neutral school-related posts, mild profanity, direct hate speech and borderline
  sarcasm/reclaimed language, reviewed by the tester for expected labels.

### Observation notes from the internal pilot

1. **Model limitation discovered during testing:** of 15 hand-written polite/indirect hate
   sentences ("Those people are a disease and should die.", "Women are inferior…"), only 1 was
   flagged. The model relies on vocabulary seen in the 2017 Twitter training data. This is the
   most important finding for users: the tool is a *first-pass filter*, not an authority.
2. **Demo feed realism:** the first hand-written feed produced almost no alerts at the default
   threshold, so the feed was replaced with examples representative of the model's actual
   behaviour (including neutral, offensive and hateful posts, plus one borderline post at 0.49
   that only flags at high sensitivity). This makes the threshold setting visible and testable.
3. **Content exposure:** without blurring, flagged slurs/profanity appear immediately in the
   feed. Blur-on-by-default was kept and the "Reveal text" button was added to feed, alerts and
   recent activity.
4. **Clarity of "why":** users wanted to know why a post was flagged. The Decision Tree's
   decision-path tokens ("Signals: kill") were surfaced on the analyser result and feed cards.
5. **Alert fatigue:** an early build refreshed alerts only on tab switch. Polling/refresh after
   each analysis and stream tick was added so the badge and dashboard counts update live.
6. **Threshold behaviour:** the borderline example "Get out of my country you dirty criminals,
   we hate you." (Hate speech 0.49) is not flagged at 0.50 but is flagged at 0.30 — this is now
   used in automated tests and explained in Settings.

### Feedback form used with testers

1. What were you thinking as you used this tool?
2. How did this solution make you feel?
3. What confused you?
4. What surprised you?
5. What do you wish the tool would do? Why?
6. Did the prediction explanation help you understand the result? (Yes / Somewhat / No)
7. Would you trust this tool to flag content for a human moderator? Why / why not?

### Refinements — now vs later

**Acted on now (prototype v1):**
- Blur flagged content by default with reveal control.
- Live-updating alert badge and dashboard statistics.
- Decision-path signal chips to explain predictions.
- Clear educational notice that the Live Monitor is a simulation and not connected to real accounts.
- High-sensitivity preset (0.30) for borderline cases; threshold explained in Settings.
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
