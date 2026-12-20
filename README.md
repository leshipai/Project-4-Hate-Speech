# Project 4: Hate Speech Detection Model

End-to-end implementation of **Project 4 — Hate Speech Detection** from the CBSE/1M1B
*AI Projects Cookbook for Classes XI & XII* (SDG 3: Good Health and Well-being).

A supervised **Decision Tree classifier** trained on 24,780 labelled tweets detects hate
speech and offensive language, wrapped in a full web prototype (**SafeSpeak**) that covers all
ten features listed in the cookbook: real-time monitoring, alerts, human review and
decision-making, user feedback, preference settings, educational resources and advocacy
reporting.

| Metric (held-out test set, 4,956 tweets) | Score |
|---|---|
| Accuracy | **0.8941** |
| Macro F1 | **0.7514** |
| Weighted F1 | **0.8994** |
| Hate-speech recall | **0.5000** |
| Offensive-language F1 | **0.9365** |
| Neither-class F1 | **0.8903** |

> The model is an educational prototype and decision-support tool for human moderators — not
> an automatic censorship system. See [Limitations](#7-limitations--ethics).

---

## 1. Quick start

```bash
git clone https://github.com/leshipai/Project-4-Hate-Speech.git
cd Project-4-Hate-Speech

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) (Optional) re-download the dataset — a copy is already in data/raw/
python src/download_data.py

# 2) (Optional) retrain + evaluate — the trained model is already in models/
python src/train_model.py

# 3) Start the local web app -> open http://127.0.0.1:5000 in your browser
python app/app.py

# 4) Command-line prediction
python src/predict.py "Good morning, have a nice day!"
python src/predict.py --threshold 0.3 "Some text to check"

# 5) Automated tests (24 tests)
python -m pytest tests -v
```

Everything runs locally. No API keys, cloud accounts or external services are needed.

---

## 2. Local web view setup (step by step)

Follow these steps to open the SafeSpeak web interface on your own computer.

### Prerequisites
- **Python 3.10 or newer** (check with `python3 --version` or `python --version`)
- `pip` (comes with Python) and a modern browser (Chrome, Firefox, Edge, Safari)
- Internet access only for the initial `pip install` / `git clone`; the app itself runs offline

### Step 1 — Clone the repository
```bash
git clone https://github.com/leshipai/Project-4-Hate-Speech.git
cd Project-4-Hate-Speech
```
(If you already downloaded the folder, just `cd` into it.)

### Step 2 — Create and activate a virtual environment
```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt or PowerShell)
python -m venv .venv
.venv\Scripts\activate
```
You should see `(.venv)` at the start of your terminal prompt.

### Step 3 — Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
This installs Flask, pandas, scikit-learn, NumPy, SciPy, matplotlib, joblib and pytest.

### Step 4 — Check the model files
The trained model is already included in the repo, so training is **not required** to run the
web app:
- `models/hate_speech_model.joblib` — Decision Tree + CountVectorizer
- `models/metrics.json` — evaluation metrics
- `data/raw/twitter_data.csv` — labelled dataset

If you want to retrain from scratch (takes ~2 minutes):
```bash
python src/train_model.py
```

### Step 5 — Start the local server
```bash
python app/app.py
```
You should see:
```
Starting Hate Speech Detection prototype on http://127.0.0.1:5000
 * Running on http://127.0.0.1:5000
```
Keep this terminal window open while using the app. The first launch automatically creates a
local SQLite database at `app/data/app.db` (analyses, alerts, reviews, feedback, reports,
settings).

### Step 6 — Open the web view
Open your browser and go to:

**http://127.0.0.1:5000**

You can also use **http://localhost:5000** — they point to the same local server.

What to try first:
1. **Dashboard** — paste a message (or click a sample button) and press **Analyse text**.
2. **Live Monitor** — press **Start monitoring** to watch the simulated feed and see alerts.
3. **Alerts / Review Queue** — acknowledge alerts and record a moderation decision.
4. **Settings** — change the sensitivity threshold or blur/sound preferences.
5. **Reports & Advocacy** — create and download an evidence report.

### Step 7 — Stop the server
Press `Ctrl + C` in the terminal where the server is running. To start it again later, just
activate the virtual environment and run `python app/app.py` again.

### Optional — use a different port
```bash
# Linux / macOS
PORT=8000 python app/app.py        # -> http://127.0.0.1:8000

# Windows PowerShell
$env:PORT=8000; python app/app.py

# Windows Command Prompt
set PORT=8000 && python app\app.py
```

### Optional — reset the app data
Delete the local database and restart the server to start with a clean dashboard:
```bash
rm -f app/data/app.db        # Windows: del app\data\app.db
python app/app.py
```

### Troubleshooting
| Problem | Fix |
|---|---|
| `python: command not found` | Use `python3` (Linux/macOS) or install Python from python.org and tick "Add Python to PATH" (Windows). |
| `ModuleNotFoundError: No module named 'flask'` | The virtual environment is not active or dependencies are missing — run `source .venv/bin/activate` (`.venv\Scripts\activate` on Windows) then `pip install -r requirements.txt`. |
| `Model artifact not found` | Run `python src/train_model.py` to regenerate `models/hate_speech_model.joblib`. |
| `Address already in use` / port 5000 busy | Start on another port with `PORT=8000 python app/app.py` (see above). On macOS, port 5000 may be used by AirPlay Receiver — use another port. |
| Browser shows "can't reach this page" | Make sure the terminal running `python app/app.py` is still open and shows no error, and that you opened `http://127.0.0.1:5000` (not https). |
| Page loads but no styles | Hard-refresh the browser (`Ctrl + Shift + R`) or check that `app/static/style.css` exists. |
| Model predictions look wrong | The model is a Decision Tree trained on 2017 English tweets and is an educational prototype — see [Limitations & ethics](#7-limitations--ethics). |

---

## 3. The ten cookbook features — where to find them

| # | Feature (from the cookbook) | Implementation in SafeSpeak |
|---|---|---|
| 1 | Accessing the Tool | Web dashboard at `/` (Flask + vanilla JS, no external CDNs) |
| 2 | Customizing Preferences | Settings tab: sensitivity presets/threshold, monitored categories, blur, alert sound |
| 3 | Real-Time Monitoring | Live Monitor tab replays a curated simulated feed (`app/data/live_feed.json`) every ~3 s |
| 4 | Receiving Alerts | Alert banner, toast notifications, optional sound, Alerts tab with status filters |
| 5 | Reviewing Detected Content | Review Queue shows text, confidence bars, severity and Decision-path words |
| 6 | Decision-Making | Reviewer marks prediction correct/incorrect and records action: no action / warn / remove / escalate |
| 7 | User Feedback | 👍/👎 + comment on every analysis; Feedback tab shows agreement rate |
| 8 | Settings Adjustment | Preferences persisted in SQLite and applied immediately to all new analyses |
| 9 | Educational Resources | Learn tab: what hate speech is, how the AI works, limits, reporting steps, helplines |
| 10 | Advocacy and Reporting | Reports tab creates evidence-backed reports exportable as Markdown/JSON + analyses CSV |

---

## 4. Repository structure

```
hate-speech-detection/
├── README.md                     ← this file
├── requirements.txt
├── data/
│   ├── raw/twitter_data.csv      ← labelled dataset (24,783 tweets, Davidson et al., 2017)
│   └── processed/cleaned_dataset.csv
├── src/
│   ├── download_data.py          ← fetch dataset from the cookbook GitHub repo
│   ├── preprocess.py             ← cleaning + correct label mapping
│   ├── train_model.py            ← tuning, training, evaluation, charts, reports
│   ├── model_utils.py            ← shared inference, settings logic, explanation
│   └── predict.py                ← CLI (single text, CSV batch, JSON output)
├── models/
│   ├── hate_speech_model.joblib  ← Decision Tree + CountVectorizer + metadata
│   └── metrics.json              ← all metrics, comparison, tuning results
├── reports/
│   ├── model_evaluation.md       ← generated evaluation report
│   ├── confusion_matrix.png
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── top_features.png
│   ├── training_log.txt
│   └── pytest_output.txt
├── app/
│   ├── app.py                    ← Flask app + SQLite (analyses, alerts, reviews, feedback, reports)
│   ├── templates/index.html      ← single-page UI
│   ├── static/style.css, app.js
│   └── data/live_feed.json       ← simulated public feed for Live Monitor
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_app.py
└── docs/
    ├── PROJECT_DOCUMENTATION.md  ← cookbook 12-step project documentation
    ├── DATA_CARD.md
    ├── MODEL_CARD.md
    ├── USER_TESTING.md
    ├── ETHICS_AND_SDG.md
    ├── VIDEO_PITCH_SCRIPT.md
    └── screenshots/
```

---

## 5. How the model works

1. **Data:** 24,783 labelled tweets from the cookbook repository
   (`twitter_data.csv`; 0 = Hate speech 1,430 · 1 = Offensive language 19,190 · 2 = Neither 4,163).
2. **Preprocessing (`src/preprocess.py`):** HTML-entity decoding, lowercase, removal of URLs,
   retweet markers, @mentions, `#` symbols, HTML tags, punctuation and numbers; English
   stop-words removed **except negations** ("not", "never", …). Three rows become empty and are
   dropped → 24,780 rows.
3. **Features:** `CountVectorizer` → 17,429 unigram tokens.
4. **Split:** stratified 68% train (16,850) / 12% validation (2,974) / 20% test (4,956), seed 42.
5. **Model:** `DecisionTreeClassifier` tuned over 34 candidates on the validation split.
   Selected: `criterion='gini'`, `min_samples_leaf=5`, `class_weight={0: 3, 1: 1, 2: 1.5}`
   → 1,024 leaves, depth 214. Class weights and a minimum leaf size trade a little accuracy
   for much better hate-speech recall and usable probabilities.
6. **Evaluation:** accuracy 0.8941, macro F1 0.7514, hate-speech recall 0.50 — better macro F1
   than Logistic Regression (0.7316), Linear SVM (0.7200), Complement NB (0.6632) and the
   majority-class dummy (0.2910). Full details in `reports/model_evaluation.md`.
7. **Inference & explanations (`src/model_utils.py`):** returns class probabilities, applies the
   user's threshold/category preferences, and lists the tokens on the Decision Tree's decision
   path as a simple explanation ("Decision-path words").

### Bugs found in the reference notebook and fixed here

The cookbook's linked notebook (`Hate_Speech_Detection_Software.ipynb`) has several issues that
we corrected and documented:

1. **Neutral tweets mislabelled as hate speech:** it maps `class` with
   `{0: "Hate speech detected", 1: "offensive language detected", 3: "No hate and offensive speech"}`.
   Class `2` ("Neither", 4,163 tweets) does not match, becomes `NaN`, and is then replaced with `0`.
   Result: all 4,163 neutral tweets enter the model as a wrong class.
2. **Output mapping contradicts the encoder:** the notebook's comment says `[0] = no hate`,
   `[1] = hate`, `[2] = offensive`, but `LabelEncoder` sorts labels alphabetically, giving
   `0 = Hate speech detected`, `1 = Offensive language detected`, `2 = offensive language…`
   (plus a separate class `0` from the bug above). Predictions are therefore misinterpreted.
3. **No evaluation:** the notebook never reports accuracy/F1/confusion matrix, so the label bug
   goes unnoticed. Our fixed pipeline scores macro F1 0.7514 vs 0.6956 for a reference-style run.
4. **Unused stemmer / Colab dependency:** `SnowballStemmer` is created but never used, and
   Google Drive mounting makes the notebook non-portable. Our code is portable and uses
   scikit-learn's bundled stop-word list (no NLTK download needed).

---

## 6. Screenshots

| Dashboard — analyse a message | Live Monitor |
|---|---|
| ![Dashboard](docs/screenshots/01_dashboard_analysis.png) | ![Live monitor](docs/screenshots/02_live_monitor.png) |

| Alerts | Review Queue & decisions |
|---|---|
| ![Alerts](docs/screenshots/03_alerts.png) | ![Review queue](docs/screenshots/04_review_queue.png) |

| Reports & advocacy | Settings |
|---|---|
| ![Reports](docs/screenshots/05_reports.png) | ![Settings](docs/screenshots/07_settings.png) |

---

## 7. Limitations & ethics

- **Keyword reliance:** a Decision Tree on word counts learns dataset-specific tokens. In our
  internal probe, 14 of 15 hand-written polite/indirect hate sentences were **not** flagged —
  the model misses implicit hate, sarcasm, new slang and local languages. Always keep a human
  reviewer in the loop.
- **Dataset bias:** labels come from US Twitter crowd-workers in 2017; African-American English
  and reclaimed language are known to be over-flagged in this dataset (Davidson et al., 2017).
- **Privacy:** no live social-media connection; the Live Monitor replays a curated local feed.
  All texts analysed are stored only in the local SQLite file `app/data/app.db`.
- **Harmful content:** the demo feed contains offensive/hateful examples; flagged content is
  blurred by default and can be revealed on demand.

More detail: [Data Card](docs/DATA_CARD.md) · [Model Card](docs/MODEL_CARD.md) ·
[Ethics & SDG](docs/ETHICS_AND_SDG.md) · [Full Project Documentation](docs/PROJECT_DOCUMENTATION.md).

---

## 8. Attribution

- Project brief: CBSE & 1M1B, *Artificial Intelligence Curriculum — AI Projects Cookbook for
  Classes XI & XII*, Project 4, pages 24–25.
- Reference repository: <https://github.com/1M1B/AI-Cookbook-Projects/tree/master/Project%204-%20Hate%20Speech%20Detection%20Model>
- Dataset: Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech
  Detection and the Problem of Offensive Language*. ICWSM.
