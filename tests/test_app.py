"""Integration tests for the Flask prototype API using a temporary database."""

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import create_app  # noqa: E402

BORDERLINE_TEXT = (
    "Don't really care if a fighters black, white, yellow or Dalmatian. "
    "If he is good he is good."
)


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=tmp_path / "test.db")
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c


def test_index_page_loads(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"SafeSpeak" in res.data
    # Sensitivity presets are rendered from the artifact's data-derived thresholds.
    assert b"Data-derived presets" in res.data
    assert b'data-preset="high"' in res.data


def test_index_is_offline_and_has_theme_toggle(client):
    """The re-skinned page must work fully offline and offer a theme toggle."""
    html = client.get("/").data.decode()

    assert 'id="theme-toggle"' in html
    assert "safespeak-theme" in html  # persisted before first paint (inline <head> script)
    assert '<meta name="color-scheme" content="light dark">' in html

    # Every <link>/<script> reference must be local or a data: URI — no CDNs,
    # no Google Fonts, no remote images, so the app renders with no internet.
    refs = []
    for tag in re.findall(r"<(?:link|script)\b[^>]*>", html):
        refs.extend(re.findall(r'(?:href|src)="([^"]*)"', tag))
    assert refs, "expected at least one <link>/<script> reference"
    for ref in refs:
        assert not ref.startswith(("http://", "https://", "//")), f"external asset: {ref}"


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["labels"] == ["Hate speech", "Offensive language", "Neither"]
    assert {"low", "balanced", "high"} <= set(data["model_metadata"]["thresholds"])


def test_analyze_neutral_and_flagged_flow(client):
    # Neutral text: not flagged, no alert.
    res = client.post("/api/analyze", json={"text": "Good morning, have a lovely day!"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["predicted_label"] == "Neither"
    assert data["flagged"] is False
    assert data["alert_id"] is None

    # Hate speech: flagged, alert created.
    res = client.post("/api/analyze", json={"text": "Go kill yourself, nobody wants you here."})
    assert res.status_code == 200
    data = res.get_json()
    assert data["predicted_label"] == "Hate speech"
    assert data["flagged"] is True
    assert data["alert_id"] is not None
    assert data["analysis_id"] is not None
    assert data["signals"]

    alerts = client.get("/api/alerts").get_json()
    assert alerts["new_count"] == 1
    assert alerts["alerts"][0]["category"] == "Hate speech"
    assert alerts["alerts"][0]["severity"] == "high"


def test_analyze_validation(client):
    assert client.post("/api/analyze", json={"text": "   "}).status_code == 400
    assert client.post("/api/analyze", json={"text": "x" * 6000}).status_code == 400


def test_settings_are_persisted_and_applied(client):
    defaults = client.get("/api/settings").get_json()
    # Fresh settings use the data-derived "balanced" preset, not a hard-coded 0.5.
    assert defaults["threshold"] == defaults["presets"]["balanced"]
    assert defaults["presets"]["high"] < defaults["presets"]["balanced"] < defaults["presets"]["low"]

    res = client.post("/api/settings", json={"threshold": 0.3, "monitor_offensive": False})
    assert res.status_code == 200
    saved = res.get_json()
    assert saved["threshold"] == 0.3
    assert saved["monitor_offensive"] is False

    assert client.get("/api/settings").get_json()["threshold"] == 0.3
    assert client.post("/api/settings", json={"threshold": 5}).status_code == 400

    # The borderline post (Hate speech ~0.47) is not flagged at the balanced preset
    # but becomes flagged at threshold 0.3.
    assert client.post("/api/analyze", json={"text": BORDERLINE_TEXT}).get_json()["flagged"] is True


def test_alerts_lifecycle(client):
    client.post("/api/analyze", json={"text": "Go kill yourself, nobody wants you here."})
    alerts = client.get("/api/alerts").get_json()["alerts"]
    alert_id = alerts[0]["id"]

    res = client.post(f"/api/alerts/{alert_id}/status", json={"status": "acknowledged"})
    assert res.status_code == 200
    assert client.get("/api/alerts").get_json()["new_count"] == 0
    assert client.get("/api/alerts?status=acknowledged").get_json()["alerts"][0]["id"] == alert_id

    assert client.post(f"/api/alerts/{alert_id}/status", json={"status": "bogus"}).status_code == 400
    assert client.post("/api/alerts/9999/status", json={"status": "acknowledged"}).status_code == 404

    client.post("/api/analyze", json={"text": "Go kill yourself, nobody wants you here."})
    assert client.post("/api/alerts/ack-all").status_code == 200
    assert client.get("/api/alerts").get_json()["new_count"] == 0


def test_review_and_decision_flow(client):
    analysis = client.post(
        "/api/analyze", json={"text": "Go kill yourself, nobody wants you here."}
    ).get_json()
    analysis_id = analysis["analysis_id"]

    queue = client.get("/api/reviews").get_json()
    assert queue["pending_count"] == 1
    assert queue["queue"][0]["analysis_id"] == analysis_id

    res = client.post(
        "/api/reviews",
        json={
            "analysis_id": analysis_id,
            "verdict": "correct",
            "action": "remove",
            "note": "Threat to safety",
        },
    )
    assert res.status_code == 201
    queue = client.get("/api/reviews").get_json()
    assert queue["pending_count"] == 0
    assert queue["queue"][0]["reviewed"] is True
    assert queue["queue"][0]["action"] == "remove"
    assert queue["history"][0]["verdict"] == "correct"

    # Alert marked as reviewed.
    alert_status = client.get("/api/alerts").get_json()["alerts"][0]["status"]
    assert alert_status == "reviewed"

    # Invalid payloads.
    bad = client.post("/api/reviews", json={"analysis_id": analysis_id, "verdict": "x", "action": "remove"})
    assert bad.status_code == 400
    missing = client.post("/api/reviews", json={"analysis_id": 9999, "verdict": "correct", "action": "warn"})
    assert missing.status_code == 404


def test_feedback_flow(client):
    analysis = client.post(
        "/api/analyze", json={"text": "You are a fucking idiot and a piece of shit."}
    ).get_json()
    analysis_id = analysis["analysis_id"]

    res = client.post(
        "/api/feedback",
        json={"analysis_id": analysis_id, "verdict": "correct", "comment": "Clearly offensive"},
    )
    assert res.status_code == 201
    res = client.post(
        "/api/feedback",
        json={"analysis_id": analysis_id, "verdict": "incorrect", "comment": "Context matters"},
    )
    assert res.status_code == 201

    fb = client.get("/api/feedback").get_json()
    assert fb["total"] == 2
    assert fb["correct"] == 1
    assert fb["incorrect"] == 1
    assert fb["agreement_rate"] == 0.5

    assert client.post("/api/feedback", json={"analysis_id": 9999, "verdict": "correct"}).status_code == 404
    assert client.post("/api/feedback", json={"analysis_id": analysis_id, "verdict": "meh"}).status_code == 400


def test_live_stream_endpoint(client):
    res = client.get("/api/stream/next?index=0")
    assert res.status_code == 200
    data = res.get_json()
    assert data["item"]["id"] == 1
    assert data["result"]["predicted_label"] == "Neither"

    # index 3 in the curated feed is a hate-speech post.
    res = client.get("/api/stream/next?index=3")
    data = res.get_json()
    assert data["item"]["id"] == 4
    assert data["result"]["flagged"] is True
    assert data["alert_id"] is not None

    # index 9 is the borderline post: not flagged at the balanced preset.
    res = client.get("/api/stream/next?index=9")
    data = res.get_json()
    assert data["item"]["id"] == 10
    assert data["result"]["flagged"] is False
    assert data["result"]["probabilities"]["Hate speech"] < 0.5


def test_stats_endpoint(client):
    client.post("/api/analyze", json={"text": "Good morning, have a lovely day!"})
    client.post("/api/analyze", json={"text": "Go kill yourself, nobody wants you here."})
    stats = client.get("/api/stats").get_json()
    assert stats["total_analyses"] == 2
    assert stats["flagged"] == 1
    assert stats["pending_alerts"] == 1
    assert stats["pending_reviews"] == 1
    assert stats["by_label"]["Neither"] == 1
    assert stats["by_label"]["Hate speech"] == 1
    assert len(stats["recent"]) == 2


def test_reports_create_export_and_csv(client):
    client.post("/api/analyze", json={"text": "Go kill yourself, nobody wants you here."})
    res = client.post(
        "/api/reports",
        json={
            "title": "Weekly summary",
            "platform": "Twitter / X",
            "category": "Hate speech",
            "description": "Repeated abusive replies observed.",
        },
    )
    assert res.status_code == 201
    report_id = res.get_json()["report_id"]

    reports = client.get("/api/reports").get_json()["reports"]
    assert reports[0]["title"] == "Weekly summary"
    assert reports[0]["evidence"]["summary_statistics"]["flagged"] == 1

    md = client.get(f"/api/reports/{report_id}/export?format=md")
    assert md.status_code == 200
    assert b"Weekly summary" in md.data
    assert b"Recommended next steps" in md.data

    js = client.get(f"/api/reports/{report_id}/export?format=json")
    assert js.status_code == 200
    assert js.get_json()["platform"] == "Twitter / X"

    assert client.get("/api/reports/9999/export").status_code == 404

    csv_res = client.get("/api/export/analyses.csv")
    assert csv_res.status_code == 200
    assert b"predicted_label" in csv_res.data
    assert b"Hate speech" in csv_res.data


def test_resources_endpoint(client):
    data = client.get("/api/resources").get_json()
    assert len(data["resources"]) >= 5
    titles = [r["title"] for r in data["resources"]]
    assert "What is hate speech?" in titles
    assert any("Helplines" in t for t in titles)
