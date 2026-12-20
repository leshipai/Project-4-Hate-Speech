# Video Pitch Script (≤ 3 minutes)

**Target length:** 2 min 50 s · **Format:** screen recording + talking head + voiceover

---

### 0:00–0:20 — Hook & team introduction
**Visual:** Team members on camera / title card "SafeSpeak — Project 4: Hate Speech Detection".
**Voiceover:**
"Every day, students and young people open their social media feeds and scroll past hate.
It stays online, it hurts real people, and reporting it can feel overwhelming. We are
[Team Name] from [School], and we built SafeSpeak — an AI-powered hate speech detection
prototype — for our CBSE AI project."

### 0:20–0:45 — The problem & who is affected
**Visual:** On-screen text: SDG 3 · Good Health and Well-being; short stats/graphics.
**Voiceover:**
"Hate speech targets people because of their race, religion, gender, disability or identity.
It increases stress, anxiety and depression for those targeted. Social media users — people
like us — need a faster way to spot harmful content, understand it and report it safely,
without silencing free expression or handing decisions to a machine."

### 0:45–1:10 — Our solution & how the AI works
**Visual:** Screenshot of dashboard analyser; animation of pipeline:
tweet → clean text → word counts → Decision Tree → label + confidence → alert.
**Voiceover:**
"Our solution has two parts. First, a supervised machine learning model: we cleaned 24,778
labelled tweets, removed 972 retweets and duplicates so the same post never appears in both
training and testing, converted the text into word counts with a CountVectorizer, and tuned a
Decision Tree classifier with five-fold cross-validation and cost-complexity pruning. We tested
it once on 4,762 unseen tweets: 89.8% accuracy, 0.76 macro-F1, and it beats several baseline
models. Second, a web tool that turns predictions into action."

### 1:10–1:45 — Live demo
**Visual:** Screen recording: paste a message → result with confidence bars and decision-path
words → Live Monitor streaming posts with blur + alerts → Review Queue decision → report export.
**Voiceover:**
"Here is SafeSpeak in action. I paste a message and immediately see the predicted class,
confidence for all three categories, and the words that influenced the Decision Tree.
In Live Monitor, posts stream in and flagged content is blurred until revealed — a high-severity
alert fires and appears in the Alerts tab. A human reviewer checks each flagged post, marks
whether the AI was right, and chooses an action: no action, warn, remove or escalate.
Users can adjust sensitivity from presets computed on validation data, give feedback, learn how
to report abuse safely, and export an advocacy report with evidence."

### 1:45–2:10 — Testing, iteration & what surprised us
**Visual:** Confusion matrix and feedback screenshots; short clip of a tester using the tool.
**Voiceover:**
"We tested every feature with 43 automated tests and a browser walkthrough. The biggest surprise
was that our model missed 14 of 15 polite, indirect hate sentences we wrote — showing how much
AI depends on its training data. So we added a human review step, blurred harmful content by
default, showed explanations, derived the sensitivity presets from validation data, and made
the loader repair a missing model automatically. We also found and fixed label bugs in the
original reference notebook."

### 2:10–2:30 — Ethics & responsibility
**Visual:** Icons/text: Human-in-the-loop · Privacy · Bias awareness · SDG 3.
**Voiceover:**
"We believe AI should support people, not police them. SafeSpeak never takes automatic action
against a user: a human always decides. Everything runs locally, harmful content is hidden by
default, and we openly document the dataset's biases and the model's limits. Our project
supports SDG 3 by helping make online spaces safer for mental health, and SDG 4 by teaching
responsible AI."

### 2:30–2:50 — Future plan & close
**Visual:** Team smiling / roadmap card: local languages, fairness audit, transformer model,
school pilot.
**Voiceover:**
"Next, we want to add Hindi and Hinglish data, run a fairness audit, test with more students
and teachers, and explore stronger contextual models. With your support, SafeSpeak can grow
from a classroom prototype into a tool that helps our school community stand up to online hate.
Thank you."

---

## Production checklist
- [ ] Screen recording at 1080p; zoom browser to 125–150% for readability.
- [ ] Blur/avoid showing real usernames or severe slurs in the final video (use the blur setting).
- [ ] Add subtitles/captions.
- [ ] Keep under 3:00; upload to YouTube/Vimeo and paste the link into the project documentation.
