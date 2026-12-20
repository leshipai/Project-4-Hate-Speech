# Project Documentation — Project 4: Hate Speech Detection Model

**Programme:** CBSE Artificial Intelligence Curriculum (Subject Code 843), Classes XI & XII
**Source brief:** *AI Projects Cookbook*, Project 4, pages 24–25
**SDG:** SDG 3 — Good Health and Well-being (with supporting SDGs 4, 9, 10, 16)
**Prototype name:** SafeSpeak

> **Team details (fill in before submission)**
>
> | Field | Details |
> |---|---|
> | School | [School name] |
> | Team members | [Name 1], [Name 2], [Name 3] |
> | Grade / Section | [Class & section] |
> | Guide teacher | [Teacher name] |
> | Video pitch link | [YouTube / Vimeo URL + password if private] |

---

## A. Project summary (cookbook format)

### 1. Problem Statement
Hate speech perpetuates discrimination and prejudice, which can result in unequal treatment
and opportunities based on factors like race, ethnicity, religion, gender or sexual
orientation. It can lead to increased stress, anxiety, depression and reduced overall
well-being for those who are targeted by it. Social-media users encounter it daily, but
recognising and reporting it is slow, inconsistent and emotionally taxing.

**How might we help** social-media users (especially students) **find a way to** spot hate
speech and offensive language quickly and report it safely **so that they can** protect
their own and others' mental well-being and take informed, responsible action?

**Refined problem statement:** Social-media users aged 13–25 are experiencing exposure to
hate speech and offensive content online today because reporting is manual, slow and users
are unsure how to classify or escalate harmful posts.

### 2. Users / Stakeholders
- **Primary users:** general public using social-media platforms such as Twitter/X, Facebook,
  Instagram and LinkedIn — particularly students aged 13–25.
- **Secondary users:** teachers, school counsellors and community moderators who review
  flagged content.
- **Stakeholders:** platform moderators, parents, advocacy groups and the wider school
  community whose mental well-being is affected by online hate.

### 3. Objectives
- Build a supervised machine-learning model that classifies text as **hate speech**,
  **offensive language** or **neither**, with transparent evaluation.
- Provide a simple tool that monitors content, raises alerts and supports **human review and
  decision-making**.
- Educate users about hate speech, AI limitations and safe reporting, and enable
  **advocacy reporting** with evidence.
- Contribute to AI research/technology learning through an open, documented, reproducible
  implementation.
- Support SDG 3 by reducing exposure to harmful content and promoting mental well-being.

### 4. Features (the 10 cookbook features, implemented)

| # | Feature | What the user can do in SafeSpeak |
|---|---|---|
| 1 | Accessing the Tool | Open the web dashboard in any modern browser; no login or install beyond Python |
| 2 | Customizing Preferences | Choose sensitivity preset/threshold and which categories to monitor |
| 3 | Real-Time Monitoring | Start/pause the Live Monitor to stream a simulated public feed through the model |
| 4 | Receiving Alerts | See high/medium severity alerts via banner, toast, optional sound and Alerts tab |
| 5 | Reviewing Detected Content | Read flagged text, confidence bars, severity and decision-path signal words |
| 6 | Decision-Making | Record verdict (correct/incorrect) and action (no action / warn / remove / escalate) |
| 7 | User Feedback | Give 👍/👎 and comments; see agreement rate in Feedback tab |
| 8 | Settings Adjustment | Change threshold (0.05–0.95), categories, blur and sound; saved persistently |
| 9 | Educational Resources | Learn tab: hate speech basics, how the AI works, limits, reporting steps, helplines |
| 10 | Advocacy and Reporting | Create evidence-backed reports and export Markdown/JSON plus analyses CSV |

### 5. AI Used
- **Machine learning — supervised learning:** `DecisionTreeClassifier` (scikit-learn) for
  three-class text classification, as specified in the cookbook.
- **Feature extraction:** `CountVectorizer` bag-of-words (17,429 unigram tokens).
- **Explainability:** tokens on the Decision Tree decision path are shown as signals.
- **Rule layer around the model:** user-defined threshold and category preferences convert
  probabilities into alerts; a human-in-the-loop review workflow handles decisions.

### 6. Data Used
- **Labelled dataset:** `twitter_data.csv` (Davidson et al., 2017) from the cookbook GitHub
  repository — 24,783 tweets labelled hate speech (1,430), offensive language (19,190) or
  neither (4,163).
- **Preprocessing:** HTML decoding, URL/mention/retweet/punctuation/number removal, lowercase,
  stop-word removal keeping negations → 24,780 rows.
- **Split:** stratified train 16,850 / validation 2,974 / test 4,956.
- **Simulated feed:** 12 curated posts in `app/data/live_feed.json` for the Live Monitor demo.
- Full details: [Data Card](DATA_CARD.md).

### 7. Solution
An end-to-end system: a reproducible Python ML pipeline (`src/`) trains, tunes, evaluates and
saves the Decision Tree model; a Flask web prototype (`app/`) loads the model and provides
analysis, live monitoring, alerts, review and decisions, feedback, settings, educational
resources and reporting. A CLI (`src/predict.py`) supports single-text and CSV batch analysis.
The user workflow is: **paste/stream text → model predicts + explains → alert if threshold
crossed → human reviews and decides → feedback is recorded → optional report is exported.**

### 8. SDG Involved
- **SDG 3 (Good Health and Well-being):** reducing exposure to hate speech and supporting
  timely reporting helps protect mental health and well-being (primary).
- Supporting: **SDG 4** (AI/digital-citizenship education), **SDG 9** (innovation prototype),
  **SDG 10** (protection of targeted groups with explicit bias awareness), **SDG 16** (safe
  reporting and accountability). See [Ethics & SDG](ETHICS_AND_SDG.md).

### 9. Future Scope
- Continuous improvement with new and local-language data (Hindi, Hinglish), periodic
  re-evaluation and active learning from reviewer feedback.
- Stronger contextual models (transformers) and probability calibration; fairness audit across
  dialects and demographics.
- Real platform integrations (with consent, privacy safeguards and rate limits), multi-user
  roles and a moderator analytics dashboard.
- Field testing with students and teachers in the school community.

---

## B. Cookbook project guidelines — 12 steps

### Step 1. Prepare for the project
We identified online hate speech as a local issue affecting our school community: students use
social media daily and have witnessed abusive comments, yet few know how to classify or report
them. The project builds skills in teamwork, problem definition, user empathy, data ethics,
model training, testing and pitching.

**Project plan (indicative):**

| Phase | Activities | Output | Timeline |
|---|---|---|---|
| Research & team | Form team, assign roles, study hate speech and AI | Team charter | Week 1 |
| Define & empathise | Problem statement, user interviews, empathy map | Problem brief | Week 1–2 |
| Ideate & design | Brainstorm, priority grid, storyboard, wireframes | Design spec | Week 2 |
| Data | Obtain dataset, check ethics, clean and split | Cleaned data + data card | Week 2–3 |
| Model | Train/tune Decision Tree, evaluate | Model + evaluation report | Week 3 |
| Prototype | Build Flask app with 10 features | Working prototype | Week 3–4 |
| Test & refine | Automated tests, browser walkthrough, feedback | Test report + refinements | Week 4 |
| Reflect & pitch | Documentation, reflections, video | Submission | Week 4–5 |

**Communication plan:** weekly 30-minute team meeting + shared task board; WhatsApp/group chat
for quick updates; shared cloud folder for documents; minutes recorded after each meeting.

### Step 2. Form a team
Suggested roles (members may hold multiple roles in a small team):

| Role | Responsibilities | Assigned to |
|---|---|---|
| Project leader | Schedule, task allocation, contact with teacher/users, resolve blockers | [Name] |
| Data expert | Dataset sourcing, ethics check, cleaning, bias review | [Name] |
| Information researcher | Research hate speech, existing tools, reporting resources | [Name] |
| Designer | User flow, wireframes, UI layout and accessibility | [Name] |
| Prototype builder / coder | Model training, Flask app, database, integration | [Name] |
| Tester | Test cases, user walkthrough, feedback log, action plan | [Name] |
| Marketing / communications | Documentation, presentation, video pitch content | [Name] |
| Video producer | Record demo, edit ≤3-minute pitch video | [Name] |

**Meeting minutes template (sample):**

| Date | Attendees | Purpose | Decisions | Action items (owner, due) |
|---|---|---|---|---|
| [date] | [names] | Finalise problem & roles | Chose hate speech detection; Decision Tree per cookbook | Clean data (Data expert, [date]); draft storyboard (Designer, [date]) |
| [date] | [names] | Review prototype | Add blur-by-default and signal words | Implement blur + signals (Coder, [date]) |

### Step 3. Define the problem
- **Issue selected:** online hate speech and its impact on young people's mental health.
- **Why it matters:** hate speech harms targeted individuals and normalises discrimination.
- **Existing solutions:** platform report buttons, keyword blocklists, human moderation — all
  useful but slow or easy to evade; AI can triage at scale if paired with human review.
- **Does it need AI?** Yes — recognising patterns in large amounts of text (natural language
  processing / classification) is an AI fit; fixed keyword rules miss context and new slang.
- **Measurable goal:** classify tweets into three categories with macro F1 ≥ 0.70 and
  hate-speech recall ≥ 0.45 on a held-out test set, and provide a tool where a flagged item can
  be reviewed and decided by a human.

### Step 4. Understand your users

**Persona 1 — Ananya, 16, student and social-media user**
- *Story:* scrolls Instagram/X daily; sees hateful comments on classmates' posts; feels upset
  but unsure whether a comment "counts" as hate speech or how to report it.
- *Needs:* quick explanation of whether content is harmful, guidance on safe reporting, and
  reassurance that she is not overreacting.
- *Success:* understands the result in seconds, knows the next step, and feels supported.

**Persona 2 — Mr. Sharma, 38, teacher / activity coordinator**
- *Story:* receives student complaints about online bullying; needs a structured way to review
  evidence without spending hours.
- *Needs:* prioritised alerts, explanation of why content was flagged, a record of decisions,
  and exportable reports for school authorities.

**Empathy map (Ananya):**

| Think & Feel | Hear | See | Say & Do |
|---|---|---|---|
| "Is this really hate speech? Should I report it? Will anything happen?" | Friends laughing it off or being hurt; adults saying "just ignore it" | Abusive replies, slurs, memes targeting identity | Screenshots the post, hesitates to report, blocks account |
| **Pains** | **Gains** | | |
| Fear of backlash; unclear categories; reporting forms are confusing | Wants quick clarity, safe reporting steps and visible support | | |

**Interview questions asked / to ask:** What hate speech have you seen online? What did you do?
What made it hard to report? What would make a tool trustworthy to you? How would you feel if
an AI flagged a post?

**Insights synthesised:** users want speed and clarity, but do not want an AI to decide
punishment; they want explanations, privacy and easy reporting guidance. These shaped the
human-in-the-loop design, blur-by-default, signal words and Learn tab.

### Step 5. Brainstorm the solution
Ideas generated:
1. Browser extension that highlights toxic comments.
2. Mobile app with a "paste a message" checker and reporting guide.
3. Web dashboard that monitors a feed and alerts moderators.
4. Chatbot that educates about hate speech.
5. Dashboard + review queue + reports (combines 2, 3 and 4).

**Priority grid (value to user vs ease of development):**

| High value / easy | High value / harder |
|---|---|
| Paste-and-check analyser; explainable result; reporting guide; sensitivity settings | Real-time monitoring of live social platforms; multi-language support; transformer model |
| **Low value / easy** | **Low value / harder** |
| Static FAQ page only | Fully automatic takedown bot (also ethically risky) |

**Chosen idea:** a web dashboard combining (a) instant text analysis with explanations,
(b) simulated real-time monitoring with alerts, (c) human review and decisions, (d) feedback,
settings, educational resources and reporting. It delivers high user value, is achievable in
the project timeframe, and covers all ten cookbook features.

### Step 6. Design the solution

**User flow / storyboard:**
1. User opens SafeSpeak dashboard and reads the educational disclaimer.
2. User pastes a message (or starts Live Monitor to watch the simulated feed).
3. Model shows predicted class, confidence bars for all three classes, severity and
   decision-path words; if threshold is crossed, an alert is created and the item enters the
   Review Queue.
4. Reviewer checks the flagged item, marks whether the AI was correct, and records a decision
   (no action / warn / remove / escalate).
5. User gives feedback (👍/👎 + comment); feedback agreement rate is tracked.
6. User adjusts preferences in Settings (sensitivity, categories, blur, sound).
7. User visits Learn for educational resources and Reporting to create/export an advocacy
   report.

**Screens implemented:** Dashboard (stats + analyser + recent activity), Live Monitor,
Alerts, Review Queue & Decisions, Feedback, Reports & Advocacy, Learn, Settings.
Screenshots: `docs/screenshots/01_dashboard_analysis.png` … `07_settings.png`.

### Step 7. Identify and collect data
- **Type:** text (English tweets) with labels.
- **Labels:** 0 = Hate speech, 1 = Offensive language, 2 = Neither.
- **Source:** cookbook repository CSV, originally Davidson et al. (2017), 24,783 labelled
  tweets. Downloaded via `src/download_data.py`.
- **Ethics:** public research dataset, no new personal data collected, content warning,
  local-only storage in the prototype, no live account access.
- **Representativeness:** large for English Twitter (2017), but imbalanced (77% offensive) and
  not representative of Indian languages or current slang — documented as a limitation.
- **Cleaning:** see `src/preprocess.py`; negations preserved; 3 empty rows dropped.
- **Reference notebook fixes:** corrected class-2 → "Neither" mapping (reference mapped 4,163
  neutral tweets to a bogus class `0`) and corrected prediction label interpretation.
- Full details: [Data Card](DATA_CARD.md).

### Step 8. Build your prototype

**AI tool / stack:** Python 3.13, pandas, NumPy, scikit-learn (CountVectorizer +
DecisionTreeClassifier), matplotlib, joblib, Flask, SQLite, vanilla HTML/CSS/JS.

**Model build (`src/train_model.py`):**
- Tuned 34 Decision Tree candidates on the validation split.
- Best: `criterion='gini'`, `min_samples_leaf=5`, `class_weight={0: 3, 1: 1, 2: 1.5}`.
- Refit on train+validation; evaluated once on test.

**Results (held-out test set, 4,956 tweets):**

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

Baseline comparison (same split): Decision Tree macro F1 **0.7514** vs Logistic Regression
0.7316, Linear SVM 0.7200, Complement NB 0.6632, Dummy 0.2910. Full report with confusion
matrix and charts: `reports/model_evaluation.md`.

**Prototype implementation:**
- `app/app.py`: Flask API + SQLite tables (`analyses`, `alerts`, `reviews`, `feedback`,
  `reports`, `settings`); applies preferences to every prediction; creates alerts and review
  items; exports reports/CSV.
- `app/templates/index.html`, `app/static/style.css`, `app/static/app.js`: single-page UI.
- `src/model_utils.py`: shared inference, decision-path explanations, settings logic.
- `src/predict.py`: CLI for single text or CSV batch.

**How to run:** `python src/train_model.py` then `python app/app.py` → http://127.0.0.1:5000.
See `README.md` for full commands.

### Step 9. Test your prototype
- **Automated tests:** 24/24 passed (`reports/pytest_output.txt`) covering preprocessing, model
  quality/predictions/thresholds, all API endpoints and user flows.
- **Browser walkthrough:** tested every tab end-to-end in Chromium; no console errors; alerts,
  reviews, feedback, settings, reports and exports all functioned (details in
  [USER_TESTING.md](USER_TESTING.md)).
- **Key observations:** model misses polite/indirect hate (14 of 15 hand-written probes not
  flagged) — hence human review is essential; flagged content blurring works; threshold 0.30
  catches borderline cases; signal words help users understand predictions.
- **Refinements made now:** blur-by-default + reveal, live-updating badges, signal words,
  simulation notice, sensitivity presets, input validation, persisted audit history.
- **Refinements for later:** local-language data, contextual models, fairness audit, external
  user testing with students/teachers, real platform integration.
- **Planned external user test:** 3–5 students + 1 teacher using the feedback form in
  [USER_TESTING.md](USER_TESTING.md).

### Step 10. Reflect as a team
- We divided work by roles but reviewed each other's work before merging; the data expert and
  coder paired on preprocessing and label checks.
- Communication: weekly stand-up + shared task board; blockers (e.g., dataset label bug,
  unclear feed behaviour) were discussed and resolved together.
- Working with users/stakeholders: teacher feedback emphasised clarity of explanations and
  safe handling of harmful content, which led to blur-by-default and the Learn tab.
- Logs of meetings and to-do lists are maintained using the templates in Step 2.

### Step 11. Reflect individually
*Each team member writes their own reflection below (template + example prompts):*

- **What surprised me?** How much model performance depends on data quality and labels — and
  that the reference notebook had a bug that mislabelled thousands of neutral tweets.
- **What did I learn about AI?** AI is not magic: cleaning, class imbalance, evaluation metrics
  and thresholds matter as much as the algorithm; explanations and human oversight build trust.
- **What did I learn about my community?** Online hate is common and its impact on mental
  health is real; small actions like reporting and supporting targeted people matter.
- **What would I do differently?** Test with real users earlier and collect more local-language
  examples.

### Step 12. Create a video pitch
Script with timings, visuals and production checklist: [VIDEO_PITCH_SCRIPT.md](VIDEO_PITCH_SCRIPT.md).
Upload the final video (≤ 3 minutes) to YouTube or Vimeo and add the URL to the team details
table at the top of this document.

---

## C. Evidence and artefacts checklist

| Deliverable | Location |
|---|---|
| Dataset (raw) | `data/raw/twitter_data.csv` |
| Cleaned dataset | `data/processed/cleaned_dataset.csv` |
| Preprocessing & label mapping | `src/preprocess.py` |
| Training & evaluation script | `src/train_model.py` |
| Trained model artifact | `models/hate_speech_model.joblib` |
| Metrics JSON | `models/metrics.json` |
| Evaluation report & charts | `reports/model_evaluation.md`, `reports/*.png` |
| Flask prototype | `app/app.py`, `app/templates/`, `app/static/` |
| CLI tool | `src/predict.py` |
| Automated tests (24) | `tests/`, `reports/pytest_output.txt` |
| Screenshots | `docs/screenshots/` |
| Data card / Model card | `docs/DATA_CARD.md`, `docs/MODEL_CARD.md` |
| User testing report | `docs/USER_TESTING.md` |
| Ethics & SDG | `docs/ETHICS_AND_SDG.md` |
| Video pitch script | `docs/VIDEO_PITCH_SCRIPT.md` |
| Setup & overview | `README.md` |
