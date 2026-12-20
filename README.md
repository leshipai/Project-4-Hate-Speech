# Project 4: Hate Speech Detection Model

End-to-end implementation of **Project 4 — Hate Speech Detection** from the CBSE/1M1B
*AI Projects Cookbook for Classes XI & XII* (SDG 3: Good Health and Well-being).

A supervised **Decision Tree classifier** trained on **23,806 unique cleaned tweets** (from
24,783 raw labelled tweets) detects hate speech and offensive language, wrapped in a full web
prototype (**SafeSpeak**) that covers all ten features listed in the cookbook: real-time
monitoring, alerts, human review and decision-making, user feedback, preference settings,
educational resources and advocacy reporting.

| Metric (held-out test set, 4,762 tweets) | Score |
|---|---|
| Accuracy | **0.8975** |
| Macro F1 | **0.7604** |
| Weighted F1 | **0.8997** |
| Hate-speech recall | **0.5018** |
| Hate-speech F1 | **0.4790** |
| Offensive-language F1 | **0.9389** |
| Neither-class F1 | **0.8634** |

> The test split was touched once, for the final evaluation. Hyper-parameters were tuned with
> 5-fold cross-validation on the training split only. The model is an educational prototype and
> decision-support tool for human moderators — not an automatic censorship system. See
> [Limitations](#7-limitations--ethics).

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

# 4) Command-line prediction (default threshold 0.52 = data-derived balanced preset)
python src/predict.py "Good morning, have a nice day!"
python src/predict.py --threshold 0.4 "Some text to check"

# 5) Automated tests (43 tests)
python -m pytest tests -v
```

Everything runs locally. No API keys, cloud accounts or external services are needed.

---

## 2. Local web view setup (step by step)

Follow these steps to open the SafeSpeak web interface on your own computer.

### Prerequisites
- **Python 3.12 or 3.13** (developed and tested on 3.13; CI also runs 3.12)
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
`requirements.txt` pins compatible releases (`pandas~=3.1`, `numpy~=2.5`,
`scikit-learn~=1.10`, `scipy~=1.18`, `matplotlib~=3.11`, `joblib~=1.6`, `flask~=3.1`,
`pytest~=9.2`) so the training and inference environment is reproducible.

### Step 4 — Check the model files
The trained model is already included in the repo, so training is **not required** to run the
web app:
- `models/hate_speech_model.joblib` — Decision Tree + CountVectorizer + metadata (thresholds,
  versions, tuning summary)
- `models/metrics.json` — evaluation metrics
- `data/raw/twitter_data.csv` — labelled dataset

If the artifact is missing or corrupt, the loader (`ensure_model` in `src/model_utils.py`)
**retrains it once automatically** with `src/train_model.py`; set `HATESPEECH_AUTO_RETRAIN=0`
to disable that and fail with an error instead. A manual retrain takes ~4 minutes (5-fold
cross-validated tuning over 18 candidates = 90 tree fits):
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
settings) with the data-derived balanced threshold (0.52) as its default.

### Step 6 — Open the web view
Open your browser and go to:

**http://127.0.0.1:5000**

You can also use **http://localhost:5000** — they point to the same local server.

What to try first:
1. **Dashboard** — paste a message (or click a sample button) and press **Analyse text**.
2. **Live Monitor** — press **Start monitoring** to watch the simulated feed and see alerts.
3. **Alerts / Review Queue** — acknowledge alerts and record a moderation decision.
4. **Settings** — compare the data-derived sensitivity presets (low 0.67 / balanced 0.52 /
   high 0.18) or move the slider, and change blur/sound preferences.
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
| `Model artifact not found` / corrupt artifact | The app normally retrains automatically once (~4 min). If `HATESPEECH_AUTO_RETRAIN=0` is set, run `python src/train_model.py` to regenerate `models/hate_speech_model.joblib`. |
| `Address already in use` / port 5000 busy | Start on another port with `PORT=8000 python app/app.py` (see above). On macOS, port 5000 may be used by AirPlay Receiver — use another port. |
| Browser shows "can't reach this page" | Make sure the terminal running `python app/app.py` is still open and shows no error, and that you opened `http://127.0.0.1:5000` (not https). |
| Page loads but no styles | Hard-refresh the browser (`Ctrl + Shift + R`) or check that `app/static/style.css` exists. |
| Model predictions look wrong | The model is a Decision Tree trained on 2017 English tweets and is an educational prototype — see [Limitations & ethics](#7-limitations--ethics). |
| Model trained on another scikit-learn version | The loader emits a warning; retrain with `python src/train_model.py` in the active environment. |

---

## 3. The ten cookbook features — where to find them

| # | Feature (from the cookbook) | Implementation in SafeSpeak |
|---|---|---|
| 1 | Accessing the Tool | Web dashboard at `/` (Flask + vanilla JS, no external CDNs) |
| 2 | Customizing Preferences | Settings tab: data-derived sensitivity presets/threshold, monitored categories, blur, alert sound |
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
├── requirements.txt              ← pinned compatible releases
├── .github/workflows/tests.yml   ← CI: Python 3.12/3.13, trains fresh model, runs tests
├── data/
│   ├── raw/twitter_data.csv      ← labelled dataset (24,783 tweets, Davidson et al., 2017)
│   └── processed/cleaned_dataset.csv
├── src/
│   ├── download_data.py          ← fetch dataset from the cookbook GitHub repo
│   ├── preprocess.py             ← cleaning, contraction/leet handling, dedup, label mapping
│   ├── train_model.py            ← CV tuning, pruning, evaluation, charts, reports
│   ├── model_utils.py            ← self-healing loader, shared inference, presets, explanation
│   └── predict.py                ← CLI (single text, CSV batch, JSON output)
├── models/
│   ├── hate_speech_model.joblib  ← Decision Tree + CountVectorizer + metadata
│   └── metrics.json              ← all metrics, comparison, tuning, thresholds
├── reports/
│   ├── model_evaluation.md       ← generated evaluation report
│   ├── confusion_matrix.png
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── top_features.png
│   ├── threshold_tradeoff.png
│   ├── training_log.txt
│   ├── auto_retrain_check.txt    ← recovery test: corrupt artifact → auto-retrain
│   └── pytest_output.txt
├── app/
│   ├── app.py                    ← Flask app + SQLite (analyses, alerts, reviews, feedback, reports)
│   ├── templates/index.html      ← single-page UI
│   ├── static/style.css, app.js
│   └── data/live_feed.json       ← simulated public feed for Live Monitor
├── tests/
│   ├── test_preprocess.py        ← cleaning, contractions, obfuscation, dedup
│   ├── test_model.py             ← model artifact, loader errors, thresholds, presets, CLI
│   └── test_app.py               ← Flask API and UI flows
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
   retweet markers, @mentions, `#` symbols, HTML tags and punctuation; English stop-words
   removed **except negations** ("not", "never", …). Contractions are expanded **before**
   punctuation removal (`don't` → `do not`, `can't` → `can not`), simple leetspeak is decoded
   (`b1tch` → `bitch`, `h8` → `hate`), and 3+ repeated letters are collapsed (`haaaaate` →
   `haate`, `nooooo` → `no`). 5 rows become empty and are dropped → **24,778 cleaned rows**.
3. **Deduplication before splitting:** removing `RT @user:` prefixes reveals retweets with
   identical cleaned text. **972 duplicate cleaned texts** (including 42 groups with
   conflicting labels) are removed before the split → **23,806 rows** used. This prevents the
   same tweet appearing in both training and test data.
4. **Features:** `CountVectorizer` → **17,282 unigram tokens**. TF-IDF unigrams+bigrams were
   benchmarked with the same pruning and did not beat `CountVectorizer` (5-fold CV macro F1
   0.7516 vs 0.7541), so the simpler cookbook vectorizer and unigram explanations were kept.
5. **Split:** stratified 80/20, seed 42 → **train 19,044 / test 4,762**. There is no separate
   validation split; the training split is cross-validated and the test split is evaluated once.
6. **Tuning & pruning (`src/train_model.py`):** `DecisionTreeClassifier` tuned with
   `GridSearchCV` over **18 candidates × 5 folds = 90 fits** on the training split only
   (`ccp_alpha` ∈ {0.0002, 0.0005, 0.001} × `min_samples_leaf` ∈ {3, 5, 10} × 2 class-weight
   settings). Selected: `ccp_alpha=0.0005`, `min_samples_leaf=3`,
   `class_weight={0: 3, 1: 1, 2: 1.5}`. Cost-complexity pruning is the key gain, shrinking the
   tree from 1,024 leaves / depth 214 to **65 leaves / depth 57**. Cross-validation macro F1 of
   the selected configuration: **0.7427 ± 0.0100**.
7. **Evaluation:** accuracy **0.8975**, macro F1 **0.7604**, hate-speech recall **0.5018** —
   better macro F1 than Logistic Regression (0.7241), Linear SVM (0.7213), Complement NB
   (0.6678) and the majority-class dummy (0.2906). Full details in
   `reports/model_evaluation.md`.
8. **Data-derived thresholds:** out-of-fold hate-speech probabilities on the training split
   set the app's sensitivity presets — **low 0.67** (OOF precision 0.45 / recall 0.31),
   **balanced 0.52** (0.42 / 0.43), **high 0.18** (0.22 / 0.65). The values are stored in the
   model artifact metadata; the app default and Settings preset buttons read from it rather
   than hard-coding numbers.
9. **Inference & explanations (`src/model_utils.py`):** returns class probabilities, applies the
   user's threshold/category preferences, and lists the tokens on the Decision Tree's decision
   path as a simple explanation ("Decision-path words"). `ensure_model` validates the artifact
   (and warns on a scikit-learn version mismatch), retraining once if it is missing or corrupt.

### Technical improvements and what the experiments showed

| Improvement | Outcome |
|---|---|
| Pinned dependencies | `requirements.txt` pins compatible minor releases; artifact metadata records the Python / scikit-learn / pandas / numpy / scipy versions it was trained with. |
| Preprocessing bug fixes | The old cleaning turned `"You can't be serious"` into `""` and deleted `b1tch` while leaving `haaaaate` unchanged. Fixed; the effect on scores alone was negligible (5-fold CV macro F1 0.7532 fixed vs 0.7541 before, within noise), so these are correctness fixes rather than accuracy claims. |
| Contraction/negation handling | Contractions expanded before punctuation stripping; negation words removed from the stop-word list. |
| Leetspeak & repeated letters | Digit-mixed tokens translated when they form real words; repeated letters collapsed to at most two (or one when the result is a stop-word/negation). |
| Deduplication before splitting | 972 duplicate cleaned texts removed (42 conflicting-label groups); prevents train/test leakage and makes the test score honest. |
| Cross-validated tuning | Replaced the single validation split with 5-fold `GridSearchCV` on the training split only; the test set stays untouched until the final evaluation. |
| Cost-complexity pruning (`ccp_alpha`) | The real modelling gain: tree shrinks from 1,024 leaves / depth 214 to 65 leaves / depth 57, improving generalisation. |
| TF-IDF + bigrams | Tested and **not** adopted: with the same pruning it was within noise / slightly below `CountVectorizer` (CV macro F1 0.7516 vs 0.7541). |
| Data-derived thresholds | Replaced hand-picked 0.70/0.50/0.30 with presets computed from out-of-fold hate-speech probabilities (0.67 / 0.52 / 0.18); stored in metadata so app and CLI stay in sync. |
| Self-healing model loader | `load_artifact` raises clear `ModelLoadError`s; `ensure_model` retrains once automatically on a missing/corrupt artifact (`HATESPEECH_AUTO_RETRAIN=0` disables). |
| CI training before tests | `.github/workflows/tests.yml` installs pinned dependencies, runs `src/train_model.py` fresh on Python 3.12 and 3.13, then runs pytest. |
| Regression tests | Expanded to **43 tests** covering contractions, leetspeak/repeats, dedup, loader errors, metadata thresholds, presets, the CLI default threshold, app flows and live stream. |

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
   goes unnoticed. Our fixed pipeline scores macro F1 0.7604; an earlier reference-style run
   scored 0.6956.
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

| Reports & advocacy | Settings (data-derived presets) |
|---|---|
| ![Reports](docs/screenshots/05_reports.png) | ![Settings](docs/screenshots/07_settings.png) |

---

## 7. Limitations & ethics

- **Keyword reliance:** a Decision Tree on word counts learns dataset-specific tokens. In our
  probes, most hand-written polite/indirect hate sentences (e.g., "Those people are a disease
  and should die.") are predicted **Neither** — the model misses implicit hate, sarcasm, new
  slang and local languages. Always keep a human reviewer in the loop.
- **Coarse leaves after pruning:** the pruned tree has only 65 leaves (17,282 possible tokens),
  so many unseen word combinations fall into a catch-all Neither leaf (≈6% hate / 8% offensive
  / 86% Neither). This is the accuracy/generalisation trade-off that made pruning worthwhile.
- **False positives:** hate-speech precision is 0.46 on the test set, so more than half of
  hate-speech flags are false positives; human review and the feedback loop are mandatory.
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
