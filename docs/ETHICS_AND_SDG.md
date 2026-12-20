# Ethics, Responsible AI and SDG Alignment

## 1. SDG mapping

### Primary — SDG 3: Good Health and Well-being
Hate speech increases stress, anxiety, depression and reduces well-being for targeted
individuals and communities (cookbook problem statement). By flagging abusive content early,
routing it to human reviewers and providing reporting/educational resources, the project
supports safer online spaces and better mental health — contributing to SDG 3 (target 3.4 on
mental health and well-being).

### Supporting SDGs
| SDG | Contribution |
|---|---|
| SDG 4 — Quality Education | Learn tab and documentation teach digital citizenship, AI literacy and how to respond to online hate; the project is a classroom-ready AI curriculum artefact. |
| SDG 9 — Industry, Innovation and Infrastructure | Demonstrates an end-to-end, reproducible AI prototype with tests and documentation. |
| SDG 10 — Reduced Inequalities | Aims to protect groups targeted by identity-based hate while explicitly documenting dataset bias so inequalities are not automated. |
| SDG 16 — Peace, Justice and Strong Institutions | Advocacy reporting workflow and escalation guidance support safe, accountable reporting of abuse. |

## 2. Ethical principles applied

| Principle | How it is implemented |
|---|---|
| **Do no harm** | Content warning; flagged text blurred by default; curated demo feed; educational disclaimer on every page; tool presented as decision support, never as an autonomous judge. |
| **Human oversight** | Every flagged post enters a Review Queue; reviewer records verdict (correct/incorrect) and action (no action / warn / remove / escalate). No automatic punishment. |
| **Transparency** | Documentation of data, model, metrics and bugs fixed; deduplication and full preprocessing disclosed; prediction probabilities and decision-path words shown; thresholds derived from validation folds rather than hand-picked; clear "simulation" notice for the live feed. |
| **Privacy & data minimisation** | No live social media connection; no personal accounts; texts stored only in a local SQLite file; export is user-initiated. |
| **Fairness & bias awareness** | Model card documents known biases of the Davidson et al. dataset (dialect and reclaimed-language false positives); metrics reported per class, not just accuracy; future scope includes fairness evaluation and local-language data. |
| **Accountability** | Alerts, reviews, feedback and reports are logged with timestamps; decisions have a named action type and optional note; feedback agreement rate is tracked. |
| **Informed consent** | Educational prototype notice explains what the tool does, its limits and how content is stored. |
| **Data ethics** | Dataset is public and cited; no attempt to identify users; no new personal data collected; raw dataset kept only for training/evaluation. |

## 3. Risks and mitigations

| Risk | Mitigation |
|---|---|
| False positives wrongly flagging jokes, reclaimed language or discussion of hate speech | Human review; reviewer "incorrect" feedback; data-derived sensitivity presets (0.67 / 0.52 / 0.18); disclaimer; documented low precision (0.46) for hate speech. |
| False negatives letting abuse slip through | High-sensitivity preset (0.18); monitoring dashboard; education on reporting; documented catch-all Neither leaf for unseen wording; future contextual models. |
| Exposure to harmful content | Blur-by-default; reveal-on-demand; content note in documentation. |
| Bias against dialects or minorities | Explicit disclosure in model card; per-class metrics; future fairness audit; avoid deployment on real users without re-validation. |
| Over-reliance on AI | Learn tab "Know the limits"; human-in-the-loop design; educational framing. |
| Privacy leakage | Local-only storage; no external API calls; no live account connection. |

## 4. Responsible use statement

SafeSpeak is an educational decision-support prototype. It must not be used to automatically
remove content, sanction users or make legal/safety determinations. Any real-world deployment
requires representative local data, fairness testing, calibrated probabilities, consent and
human accountability.
