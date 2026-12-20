# Data Card — Twitter Hate Speech / Offensive Language Dataset

## 1. Dataset identity

| Field | Value |
|---|---|
| Name | Hate Speech and Offensive Language Dataset (Davidson et al., 2017) |
| File used | `data/raw/twitter_data.csv` |
| Project source | CBSE AI Projects Cookbook GitHub repo, `Project 4- Hate Speech Detection Model/twitter_data.csv` |
| Original citation | Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech Detection and the Problem of Offensive Language*. Proceedings of ICWSM. |
| Size | 24,783 raw rows; after cleaning, 972 duplicate cleaned texts (mostly retweets) are removed → 23,806 unique rows |
| Format | CSV with columns `Unnamed: 0, count, hate_speech, offensive_language, neither, class, tweet` |
| Language | English (Twitter, 2017-era slang and spelling) |

## 2. Label definition

The dataset has three classes, based on majority vote of crowd annotators (`count` = number of
annotators; the per-class vote counts are in `hate_speech`, `offensive_language`, `neither`):

| `class` | Label used in this project | Rows | Share |
|---|---|---|---|
| 0 | Hate speech | 1,430 | 5.8% |
| 1 | Offensive language | 19,190 | 77.4% |
| 2 | Neither | 4,163 | 16.8% |

- **Hate speech:** language that attacks or demeans a group based on race, ethnicity, religion,
  gender, sexual orientation, disability or nationality.
- **Offensive language:** profanity/insults that do not necessarily target a protected group.
- **Neither:** neither hate speech nor offensive language.

## 3. Collection and labelling

- Tweets were collected from Twitter in 2017 using hate-speech-related keywords and public
  streams; each tweet was labelled by multiple crowd-workers (majority vote used).
- The dataset is public and widely used in NLP research; the cookbook repository distributes the
  CSV directly.
- **Label noise and duplicate conflicts:** annotator disagreement exists; some rows with
  `hate_speech > 0` have `class = 1`, reclaimed language appears in the hate class, and 42
  duplicate-text groups in the raw data have conflicting labels (first occurrence kept). The
  CSV does not contain user-identifying profile data beyond public tweet text and @mentions.

## 4. Preprocessing applied (see `src/preprocess.py`)

1. Decode HTML entities (`&amp;`, `&#128514;`, `&lt;`, …).
2. Lowercase; remove URLs, retweet prefixes (`RT @user:`), @mentions, HTML tags, punctuation
   and numbers; convert `#hashtag` to `hashtag`; translate simple leetspeak in digit-mixed
   tokens (`b1tch` → `bitch`, `h8` → `hate`); drop pure numbers/ordinals.
3. Expand English contractions **before** punctuation removal (`don't` → `do not`,
   `can't` → `can not`) so negations are preserved instead of becoming stray letters.
4. Collapse runs of 3+ repeated letters (`haaaaate` → `haate`, `nooooo` → `no`).
5. Remove English stop-words from scikit-learn's bundled list **except negation words**
   (`not`, `never`, `no`, `nothing`, …) because they change meaning.
6. Join remaining tokens with spaces. 5 tweets become empty and are dropped → **24,778 rows**.
7. Save `data/processed/cleaned_dataset.csv` with `tweet`, `clean_text`, `class`, `label`.

We deliberately do **not** use external stemming/stop-word downloads so the pipeline is
reproducible offline.

## 5. Duplicates and splits

Stripping `RT @user:` reveals retweets with identical cleaned text. **972 duplicate cleaned
texts** are removed **before splitting** (`keep="first"`), including 42 duplicate groups whose
rows had conflicting labels. This leaves **23,806 unique rows** and prevents the same tweet
from leaking across training and test data.

| Split | Rows | Share | Purpose |
|---|---|---|---|
| Train | 19,044 | 80% | 5-fold cross-validated tuning (18 candidates) and final refit |
| Test | 4,762 | 20% | Final unbiased evaluation (used once) |

Stratified by class, `random_state=42`. Hyper-parameters are selected with 5-fold
`StratifiedKFold` on the training split only; the best pipeline is refit on the full training
split and evaluated once on the untouched test set. Sensitivity thresholds are derived from
out-of-fold hate-speech probabilities on the training split. There is no separate validation
split.

## 6. Known biases and ethical risks

- **Demographic bias:** prior research on this dataset (Davidson et al., 2017; Sap et al., 2019)
  shows higher false-positive rates for African-American English and for posts using reclaimed
  slurs or discussing racism.
- **Temporal and cultural drift:** 2017 US Twitter slang; not representative of Indian English,
  Hindi or other local languages/contexts.
- **Class imbalance:** 77% offensive-language rows; a naive model can score 77% accuracy while
  detecting 0% hate speech. We therefore tune and report macro F1 and hate-speech recall.
- **Content warning:** raw and cleaned files contain profanity, slurs and hate speech. They are
  used strictly for training/evaluation; the prototype blurs flagged content by default.
- **Privacy:** the dataset contains public tweet text and @handles; do not attempt to identify
  or contact users. The prototype stores user-entered texts locally only.

## 7. Recommended use

Use for education, prototyping and research on text classification. Do **not** use this model
or dataset to make automated decisions about individuals, to build a production moderation
system without re-validation, or to infer sensitive attributes.
