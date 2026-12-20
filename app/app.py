"""Flask prototype for Project 4: Hate Speech Detection Model.

Implements the ten features listed in the CBSE AI Projects Cookbook:
 1. Accessing the Tool            -> web dashboard
 2. Customizing Preferences       -> Settings tab (sensitivity, monitored categories, blur, sound)
 3. Real-Time Monitoring          -> Live Monitor tab (simulated public feed)
 4. Receiving Alerts              -> Alerts tab + live alert banner/toast
 5. Reviewing Detected Content    -> Review Queue tab with explanation signals
 6. Decision-Making               -> review actions (no action / warn / remove / escalate)
 7. User Feedback                 -> thumbs up/down + comments on every analysis
 8. Settings Adjustment           -> persisted in SQLite, applied to every prediction
 9. Educational Resources         -> Learn tab
10. Advocacy and Reporting        -> Reports tab + exportable reports/evidence

Run:
    python app/app.py            # http://127.0.0.1:5000
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, g, jsonify, render_template, request

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import HateSpeechDetector  # noqa: E402

DEFAULT_DB_PATH = APP_DIR / "data" / "app.db"
LIVE_FEED_PATH = APP_DIR / "data" / "live_feed.json"

RESOURCES = [
    {
        "title": "What is hate speech?",
        "icon": "book",
        "body": (
            "Hate speech attacks or demeans people because of who they are — their race, "
            "religion, ethnicity, gender, sexual orientation, disability or nationality. "
            "It is different from criticism or disagreement: it targets identity, not ideas. "
            "Offensive language (profanity, insults) is also harmful but may not target a group."
        ),
        "link": "https://www.un.org/en/hate-speech/understanding-hate-speech/what-is-hate-speech",
    },
    {
        "title": "How this AI works",
        "icon": "cpu",
        "body": (
            "Tweets are cleaned (links, mentions, punctuation and filler words removed, "
            "contractions expanded so negations survive, simple obfuscation normalised) and "
            "converted into word counts with a CountVectorizer. Duplicate retweets are removed "
            "before splitting. A supervised Decision Tree classifier, trained on 23,806 unique "
            "labelled tweets, learns token patterns for three classes: hate speech, offensive "
            "language and neither. The tree's decision path also shows which words influenced "
            "each prediction."
        ),
        "link": None,
    },
    {
        "title": "Know the limits",
        "icon": "alert",
        "body": (
            "This model only understands the words it saw in training. It can miss sarcasm, "
            "implicit hate, new slang or local languages, and it can wrongly flag reclaimed "
            "language, jokes or discussions about hate speech. Always keep a human in the loop "
            "before taking action against a user."
        ),
        "link": None,
    },
    {
        "title": "If you see hate speech online",
        "icon": "shield",
        "body": (
            "1) Do not reply or amplify the post. 2) Take a screenshot for evidence. "
            "3) Use the platform's report button and select the hate-speech category. "
            "4) Block or mute the account. 5) Check on the person targeted and offer support. "
            "6) If there is a threat to safety, tell a trusted adult or the authorities."
        ),
        "link": None,
    },
    {
        "title": "Helplines and reporting (India)",
        "icon": "phone",
        "body": (
            "National Cyber Crime Reporting Portal: cybercrime.gov.in | Cyber Crime Helpline: 1930. "
            "Emergency: 112. Childline: 1098. Women's Helpline: 181. "
            "Most social platforms also have in-app reporting tools (e.g., 'Report post')."
        ),
        "link": "https://cybercrime.gov.in",
    },
    {
        "title": "Being an upstander",
        "icon": "heart",
        "body": (
            "Support the person being targeted, document the incident, report it through proper "
            "channels, and raise awareness in your school or community. Promoting empathy and "
            "digital citizenship is a key part of reducing online hate."
        ),
        "link": None,
    },
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    cleaned_text TEXT,
    predicted_label TEXT NOT NULL,
    p_hate REAL NOT NULL DEFAULT 0,
    p_offensive REAL NOT NULL DEFAULT 0,
    p_neither REAL NOT NULL DEFAULT 0,
    flagged INTEGER NOT NULL DEFAULT 0,
    severity TEXT NOT NULL DEFAULT 'none',
    source TEXT NOT NULL DEFAULT 'manual',
    signals TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL,
    FOREIGN KEY (analysis_id) REFERENCES analyses (id)
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    action TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (analysis_id) REFERENCES analyses (id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (analysis_id) REFERENCES analyses (id)
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT,
    platform TEXT,
    category TEXT,
    evidence TEXT,
    created_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_app(
    db_path: str | os.PathLike | None = None,
    model_path: str | os.PathLike | None = None,
) -> Flask:
    app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))
    app.config["DB_PATH"] = str(db_path or os.environ.get("HATE_SPEECH_DB", DEFAULT_DB_PATH))
    app.config["JSON_SORT_KEYS"] = False

    Path(app.config["DB_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    detector = HateSpeechDetector(model_path) if model_path else HateSpeechDetector()
    app.config["DETECTOR"] = detector

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------
    def get_db() -> sqlite3.Connection:
        if "db" not in g:
            conn = sqlite3.connect(app.config["DB_PATH"])
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            g.db = conn
        return g.db

    @app.teardown_appcontext
    def close_db(_exc=None):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    def init_db() -> None:
        conn = sqlite3.connect(app.config["DB_PATH"])
        conn.executescript(SCHEMA)
        row = conn.execute("SELECT value FROM settings WHERE key = 'preferences'").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('preferences', ?)",
                (json.dumps(detector.default_settings),),
            )
        conn.commit()
        conn.close()

    init_db()

    def load_settings() -> dict:
        base = detector.default_settings
        row = get_db().execute("SELECT value FROM settings WHERE key = 'preferences'").fetchone()
        stored = json.loads(row["value"]) if row else {}
        settings = {**base, **stored}
        # Clamp / type-normalise.
        settings["threshold"] = min(max(float(settings.get("threshold", base["threshold"])), 0.05), 0.95)
        for key in ("monitor_hate", "monitor_offensive", "blur_flagged", "alert_sound"):
            settings[key] = bool(settings.get(key, base[key]))
        return settings

    def save_settings(new_settings: dict) -> dict:
        base = detector.default_settings
        merged = {**load_settings(), **new_settings}
        merged["threshold"] = min(max(float(merged.get("threshold", base["threshold"])), 0.05), 0.95)
        for key in ("monitor_hate", "monitor_offensive", "blur_flagged", "alert_sound"):
            merged[key] = bool(merged.get(key, base[key]))
        get_db().execute(
            "INSERT INTO settings (key, value) VALUES ('preferences', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (json.dumps(merged),),
        )
        get_db().commit()
        return merged

    def record_analysis(result, source: str) -> tuple[int, int | None]:
        db = get_db()
        probs = result.probabilities
        cur = db.execute(
            """INSERT INTO analyses
               (text, cleaned_text, predicted_label, p_hate, p_offensive, p_neither,
                flagged, severity, source, signals, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.text,
                result.cleaned_text,
                result.predicted_label,
                probs.get("Hate speech", 0.0),
                probs.get("Offensive language", 0.0),
                probs.get("Neither", 0.0),
                1 if result.flagged else 0,
                result.severity,
                source,
                json.dumps(result.signals),
                result.created_at,
            ),
        )
        analysis_id = cur.lastrowid
        alert_id = None
        if result.flagged:
            category = result.categories_triggered[0]
            confidence = probs.get(category, 0.0)
            message = (
                f"{'High' if result.severity == 'high' else 'Medium'}-severity {category.lower()} "
                f"detected (confidence {confidence:.0%}) in {source.replace('_', ' ')} content."
            )
            cur2 = db.execute(
                """INSERT INTO alerts (analysis_id, category, severity, message, status, created_at)
                   VALUES (?, ?, ?, ?, 'new', ?)""",
                (analysis_id, category, result.severity, message, result.created_at),
            )
            alert_id = cur2.lastrowid
        db.commit()
        return analysis_id, alert_id

    def row_to_analysis(row) -> dict:
        return {
            "id": row["id"],
            "text": row["text"],
            "cleaned_text": row["cleaned_text"],
            "predicted_label": row["predicted_label"],
            "probabilities": {
                "Hate speech": row["p_hate"],
                "Offensive language": row["p_offensive"],
                "Neither": row["p_neither"],
            },
            "flagged": bool(row["flagged"]),
            "severity": row["severity"],
            "source": row["source"],
            "signals": json.loads(row["signals"] or "[]"),
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            presets=detector.presets,
            threshold_summary=detector.threshold_summary(),
        )

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "labels": detector.labels,
                "model_metadata": detector.metadata,
            }
        )

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    @app.post("/api/analyze")
    def analyze():
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        if not text:
            return jsonify({"error": "Please enter some text to analyse."}), 400
        if len(text) > 5000:
            return jsonify({"error": "Text is too long (max 5000 characters)."}), 400
        source = payload.get("source", "manual")
        result = detector.analyze(text, load_settings())
        analysis_id, alert_id = record_analysis(result, source)
        response = result.to_dict()
        response["id"] = analysis_id
        response["analysis_id"] = analysis_id
        response["alert_id"] = alert_id
        return jsonify(response)

    # ------------------------------------------------------------------
    # Live monitor (simulated stream)
    # ------------------------------------------------------------------
    @app.get("/api/stream/next")
    def stream_next():
        if not LIVE_FEED_PATH.exists():
            return jsonify({"error": "Live feed file missing."}), 404
        feed = json.loads(LIVE_FEED_PATH.read_text(encoding="utf-8"))
        try:
            index = int(request.args.get("index", 0))
        except ValueError:
            index = 0
        item = feed[index % len(feed)]
        result = detector.analyze(item["text"], load_settings())
        analysis_id, alert_id = record_analysis(result, "live_monitor")
        return jsonify(
            {
                "index": index,
                "feed_size": len(feed),
                "item": item,
                "analysis_id": analysis_id,
                "alert_id": alert_id,
                "result": result.to_dict(),
            }
        )

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------
    @app.get("/api/alerts")
    def list_alerts():
        status = request.args.get("status")
        query = (
            "SELECT a.id, a.analysis_id, a.category, a.severity, a.message, a.status, a.created_at, "
            "an.text, an.predicted_label, an.p_hate, an.p_offensive, an.p_neither "
            "FROM alerts a JOIN analyses an ON an.id = a.analysis_id "
        )
        params: list = []
        if status and status != "all":
            query += "WHERE a.status = ? "
            params.append(status)
        query += "ORDER BY a.id DESC LIMIT 100"
        rows = get_db().execute(query, params).fetchall()
        return jsonify(
            {
                "alerts": [
                    {
                        "id": r["id"],
                        "analysis_id": r["analysis_id"],
                        "category": r["category"],
                        "severity": r["severity"],
                        "message": r["message"],
                        "status": r["status"],
                        "created_at": r["created_at"],
                        "text": r["text"],
                        "predicted_label": r["predicted_label"],
                        "probabilities": {
                            "Hate speech": r["p_hate"],
                            "Offensive language": r["p_offensive"],
                            "Neither": r["p_neither"],
                        },
                    }
                    for r in rows
                ],
                "new_count": get_db()
                .execute("SELECT COUNT(*) AS c FROM alerts WHERE status = 'new'")
                .fetchone()["c"],
            }
        )

    @app.post("/api/alerts/<int:alert_id>/status")
    def update_alert(alert_id: int):
        payload = request.get_json(silent=True) or {}
        status = payload.get("status")
        if status not in {"new", "acknowledged", "dismissed", "reviewed"}:
            return jsonify({"error": "Invalid status."}), 400
        db = get_db()
        cur = db.execute("UPDATE alerts SET status = ? WHERE id = ?", (status, alert_id))
        db.commit()
        if cur.rowcount == 0:
            return jsonify({"error": "Alert not found."}), 404
        return jsonify({"ok": True, "id": alert_id, "status": status})

    @app.post("/api/alerts/ack-all")
    def ack_all_alerts():
        db = get_db()
        db.execute("UPDATE alerts SET status = 'acknowledged' WHERE status = 'new'")
        db.commit()
        return jsonify({"ok": True})

    # ------------------------------------------------------------------
    # Reviews / decisions
    # ------------------------------------------------------------------
    @app.get("/api/reviews")
    def list_reviews():
        db = get_db()
        items = db.execute(
            """SELECT an.id, an.text, an.predicted_label, an.p_hate, an.p_offensive, an.p_neither,
                      an.severity, an.source, an.signals, an.created_at,
                      (SELECT r.verdict FROM reviews r WHERE r.analysis_id = an.id ORDER BY r.id DESC LIMIT 1) AS verdict,
                      (SELECT r.action  FROM reviews r WHERE r.analysis_id = an.id ORDER BY r.id DESC LIMIT 1) AS action,
                      (SELECT r.note    FROM reviews r WHERE r.analysis_id = an.id ORDER BY r.id DESC LIMIT 1) AS note
               FROM analyses an
               WHERE an.flagged = 1
               ORDER BY (verdict IS NOT NULL), an.id DESC
               LIMIT 100"""
        ).fetchall()
        queue = []
        for r in items:
            queue.append(
                {
                    "analysis_id": r["id"],
                    "text": r["text"],
                    "predicted_label": r["predicted_label"],
                    "probabilities": {
                        "Hate speech": r["p_hate"],
                        "Offensive language": r["p_offensive"],
                        "Neither": r["p_neither"],
                    },
                    "severity": r["severity"],
                    "source": r["source"],
                    "signals": json.loads(r["signals"] or "[]"),
                    "created_at": r["created_at"],
                    "reviewed": r["verdict"] is not None,
                    "verdict": r["verdict"],
                    "action": r["action"],
                    "note": r["note"],
                }
            )
        history = db.execute(
            """SELECT r.id, r.analysis_id, r.verdict, r.action, r.note, r.created_at, an.text
               FROM reviews r JOIN analyses an ON an.id = r.analysis_id
               ORDER BY r.id DESC LIMIT 50"""
        ).fetchall()
        return jsonify(
            {
                "queue": queue,
                "history": [dict(h) for h in history],
                "pending_count": sum(1 for q in queue if not q["reviewed"]),
            }
        )

    @app.post("/api/reviews")
    def create_review():
        payload = request.get_json(silent=True) or {}
        analysis_id = payload.get("analysis_id")
        verdict = payload.get("verdict")
        action = payload.get("action")
        note = (payload.get("note") or "").strip()[:1000]
        if not analysis_id:
            return jsonify({"error": "analysis_id is required."}), 400
        if verdict not in {"correct", "incorrect"}:
            return jsonify({"error": "verdict must be 'correct' or 'incorrect'."}), 400
        if action not in {"no_action", "warn", "remove", "escalate"}:
            return jsonify({"error": "action must be no_action, warn, remove or escalate."}), 400
        db = get_db()
        exists = db.execute("SELECT id FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not exists:
            return jsonify({"error": "Analysis not found."}), 404
        cur = db.execute(
            "INSERT INTO reviews (analysis_id, verdict, action, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (analysis_id, verdict, action, note, utcnow()),
        )
        db.execute(
            "UPDATE alerts SET status = 'reviewed' WHERE analysis_id = ? AND status != 'dismissed'",
            (analysis_id,),
        )
        db.commit()
        return jsonify({"ok": True, "review_id": cur.lastrowid}), 201

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------
    @app.post("/api/feedback")
    def create_feedback():
        payload = request.get_json(silent=True) or {}
        analysis_id = payload.get("analysis_id")
        verdict = payload.get("verdict")
        comment = (payload.get("comment") or "").strip()[:1000]
        if not analysis_id:
            return jsonify({"error": "analysis_id is required."}), 400
        if verdict not in {"correct", "incorrect"}:
            return jsonify({"error": "verdict must be 'correct' or 'incorrect'."}), 400
        db = get_db()
        if not db.execute("SELECT id FROM analyses WHERE id = ?", (analysis_id,)).fetchone():
            return jsonify({"error": "Analysis not found."}), 404
        cur = db.execute(
            "INSERT INTO feedback (analysis_id, verdict, comment, created_at) VALUES (?, ?, ?, ?)",
            (analysis_id, verdict, comment, utcnow()),
        )
        db.commit()
        return jsonify({"ok": True, "feedback_id": cur.lastrowid}), 201

    @app.get("/api/feedback")
    def list_feedback():
        rows = get_db().execute(
            """SELECT f.id, f.analysis_id, f.verdict, f.comment, f.created_at,
                      an.text, an.predicted_label
               FROM feedback f JOIN analyses an ON an.id = f.analysis_id
               ORDER BY f.id DESC LIMIT 100"""
        ).fetchall()
        total = len(rows)
        correct = sum(1 for r in rows if r["verdict"] == "correct")
        return jsonify(
            {
                "feedback": [dict(r) for r in rows],
                "total": total,
                "correct": correct,
                "incorrect": total - correct,
                "agreement_rate": round(correct / total, 4) if total else None,
            }
        )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings():
        return jsonify({**load_settings(), "presets": detector.presets})

    @app.post("/api/settings")
    def update_settings():
        payload = request.get_json(silent=True) or {}
        allowed = {
            "threshold", "monitor_hate", "monitor_offensive",
            "blur_flagged", "alert_sound", "sensitivity_preset",
        }
        updates = {k: v for k, v in payload.items() if k in allowed}
        if "threshold" in updates:
            try:
                updates["threshold"] = float(updates["threshold"])
            except (TypeError, ValueError):
                return jsonify({"error": "threshold must be a number."}), 400
            if not 0.05 <= updates["threshold"] <= 0.95:
                return jsonify({"error": "threshold must be between 0.05 and 0.95."}), 400
        return jsonify({**save_settings(updates), "presets": detector.presets})

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    @app.get("/api/stats")
    def stats():
        db = get_db()
        total = db.execute("SELECT COUNT(*) AS c FROM analyses").fetchone()["c"]
        flagged = db.execute("SELECT COUNT(*) AS c FROM analyses WHERE flagged = 1").fetchone()["c"]
        by_label = {
            row["predicted_label"]: row["c"]
            for row in db.execute(
                "SELECT predicted_label, COUNT(*) AS c FROM analyses GROUP BY predicted_label"
            ).fetchall()
        }
        pending_alerts = db.execute(
            "SELECT COUNT(*) AS c FROM alerts WHERE status = 'new'"
        ).fetchone()["c"]
        pending_reviews = db.execute(
            """SELECT COUNT(*) AS c FROM analyses an
               WHERE an.flagged = 1 AND NOT EXISTS
               (SELECT 1 FROM reviews r WHERE r.analysis_id = an.id)"""
        ).fetchone()["c"]
        fb = db.execute(
            """SELECT SUM(verdict = 'correct') AS correct, COUNT(*) AS total FROM feedback"""
        ).fetchone()
        recent_rows = db.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT 8"
        ).fetchall()
        actions = {
            row["action"]: row["c"]
            for row in db.execute(
                "SELECT action, COUNT(*) AS c FROM reviews GROUP BY action"
            ).fetchall()
        }
        return jsonify(
            {
                "total_analyses": total,
                "flagged": flagged,
                "flagged_rate": round(flagged / total, 4) if total else 0,
                "by_label": {
                    label: by_label.get(label, 0) for label in detector.labels
                },
                "pending_alerts": pending_alerts,
                "pending_reviews": pending_reviews,
                "feedback_total": fb["total"] or 0,
                "feedback_correct": fb["correct"] or 0,
                "feedback_agreement": (
                    round((fb["correct"] or 0) / fb["total"], 4) if fb["total"] else None
                ),
                "review_actions": actions,
                "recent": [row_to_analysis(r) for r in recent_rows],
            }
        )

    # ------------------------------------------------------------------
    # Educational resources
    # ------------------------------------------------------------------
    @app.get("/api/resources")
    def resources():
        return jsonify({"resources": RESOURCES})

    # ------------------------------------------------------------------
    # Advocacy & reporting
    # ------------------------------------------------------------------
    @app.post("/api/reports")
    def create_report():
        payload = request.get_json(silent=True) or {}
        title = (payload.get("title") or "").strip()
        if not title:
            return jsonify({"error": "A report title is required."}), 400
        db = get_db()
        stats_row = {
            "total_analyses": db.execute("SELECT COUNT(*) AS c FROM analyses").fetchone()["c"],
            "flagged": db.execute("SELECT COUNT(*) AS c FROM analyses WHERE flagged = 1").fetchone()["c"],
            "hate_speech": db.execute(
                "SELECT COUNT(*) AS c FROM analyses WHERE predicted_label = 'Hate speech'"
            ).fetchone()["c"],
            "offensive_language": db.execute(
                "SELECT COUNT(*) AS c FROM analyses WHERE predicted_label = 'Offensive language'"
            ).fetchone()["c"],
        }
        evidence = payload.get("evidence") or {}
        if not isinstance(evidence, dict):
            evidence = {}
        evidence.setdefault("summary_statistics", stats_row)
        evidence.setdefault("generated_at", utcnow())
        cur = db.execute(
            """INSERT INTO reports (title, description, platform, category, evidence, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                title[:200],
                (payload.get("description") or "").strip()[:4000],
                (payload.get("platform") or "").strip()[:120],
                (payload.get("category") or "Hate speech").strip()[:120],
                json.dumps(evidence),
                utcnow(),
            ),
        )
        db.commit()
        return jsonify({"ok": True, "report_id": cur.lastrowid}), 201

    @app.get("/api/reports")
    def list_reports():
        rows = get_db().execute("SELECT * FROM reports ORDER BY id DESC LIMIT 50").fetchall()
        reports = []
        for r in rows:
            d = dict(r)
            try:
                d["evidence"] = json.loads(d["evidence"] or "{}")
            except json.JSONDecodeError:
                d["evidence"] = {}
            reports.append(d)
        return jsonify({"reports": reports})

    @app.get("/api/reports/<int:report_id>/export")
    def export_report(report_id: int):
        row = get_db().execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            return jsonify({"error": "Report not found."}), 404
        fmt = request.args.get("format", "md").lower()
        try:
            evidence = json.loads(row["evidence"] or "{}")
        except json.JSONDecodeError:
            evidence = {}
        if fmt == "json":
            payload = {**dict(row), "evidence": evidence}
            return Response(
                json.dumps(payload, indent=2),
                mimetype="application/json",
                headers={"Content-Disposition": f"attachment; filename=report_{report_id}.json"},
            )
        md = (
            f"# {row['title']}\n\n"
            f"- **Report ID:** {row['id']}\n"
            f"- **Created:** {row['created_at']}\n"
            f"- **Platform:** {row['platform'] or 'N/A'}\n"
            f"- **Category:** {row['category'] or 'Hate speech'}\n\n"
            f"## Description\n\n{row['description'] or '_No description provided._'}\n\n"
            f"## Evidence & summary statistics\n\n```json\n{json.dumps(evidence, indent=2)}\n```\n\n"
            "## Recommended next steps\n\n"
            "1. Submit this report through the platform's in-app reporting tool.\n"
            "2. Preserve screenshots / URLs of the offending content.\n"
            "3. If there is a threat to someone's safety, contact local authorities or a trusted adult.\n"
            "4. Support the person who was targeted and check in on them.\n"
        )
        return Response(
            md,
            mimetype="text/markdown",
            headers={"Content-Disposition": f"attachment; filename=report_{report_id}.md"},
        )

    @app.get("/api/export/analyses.csv")
    def export_analyses():
        rows = get_db().execute("SELECT * FROM analyses ORDER BY id DESC LIMIT 1000").fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["id", "created_at", "source", "text", "predicted_label", "p_hate",
             "p_offensive", "p_neither", "flagged", "severity", "signals"]
        )
        for r in rows:
            writer.writerow(
                [r["id"], r["created_at"], r["source"], r["text"], r["predicted_label"],
                 r["p_hate"], r["p_offensive"], r["p_neither"], r["flagged"],
                 r["severity"], r["signals"]]
            )
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=analyses_export.csv"},
        )

    return app


app = create_app() if __name__ == "__main__" else None


if __name__ == "__main__":
    application = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Starting Hate Speech Detection prototype on http://127.0.0.1:{port}")
    application.run(host="127.0.0.1", port=port, debug=debug)
