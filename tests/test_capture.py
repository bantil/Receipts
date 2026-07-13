from __future__ import annotations

from datetime import date

from receipts import capture
from receipts.capture import ExtractedPrediction

from tests.conftest import make_person


def _extracted(**overrides) -> ExtractedPrediction:
    data = {
        "person_name": "Jane Forecaster",
        "person_handle": "janef",
        "text": "Bitcoin will hit $500k by end of 2027.",
        "made_at": date(2026, 7, 1),
        "deadline": date(2027, 12, 31),
        "category": "economics",
        "source_type": "tweet",
        "confidence_pct": 90.0,
        "source_url": "https://x.com/janef/status/1",
    }
    data.update(overrides)
    return ExtractedPrediction(**data)


def test_capture_page_renders_unconfigured_notice(client, monkeypatch):
    monkeypatch.setattr(capture, "is_configured", lambda: False)
    resp = client.get("/capture")
    assert resp.status_code == 200
    assert "ANTHROPIC_API_KEY" in resp.text


def test_capture_post_rejected_when_unconfigured(client, monkeypatch):
    monkeypatch.setattr(capture, "is_configured", lambda: False)
    resp = client.post("/capture", data={"raw_text": "some tweet"})
    assert resp.status_code == 400
    assert "disabled" in resp.text


def test_capture_prefills_form_with_matched_person(client, db, monkeypatch):
    person = make_person(db, name="Jane Forecaster", handle="janef")
    monkeypatch.setattr(capture, "is_configured", lambda: True)
    monkeypatch.setattr(
        capture, "extract_prediction", lambda raw, **kw: _extracted()
    )
    resp = client.post("/capture", data={"raw_text": "Bitcoin will hit $500k..."})
    assert resp.status_code == 200
    assert "Bitcoin will hit $500k by end of 2027." in resp.text
    assert "Matched existing person: Jane Forecaster" in resp.text
    assert f'value="{person.id}" selected' in resp.text
    assert 'value="2027-12-31"' in resp.text
    assert 'value="90"' in resp.text


def test_capture_unmatched_person_shows_hint(client, db, monkeypatch):
    monkeypatch.setattr(capture, "is_configured", lambda: True)
    monkeypatch.setattr(
        capture,
        "extract_prediction",
        lambda raw, **kw: _extracted(person_name="Unknown Guy", person_handle=None),
    )
    resp = client.post("/capture", data={"raw_text": "quote"})
    assert resp.status_code == 200
    assert "No existing person matched" in resp.text
    assert "Unknown Guy" in resp.text


def test_capture_extraction_failure_shows_error(client, monkeypatch):
    monkeypatch.setattr(capture, "is_configured", lambda: True)

    def boom(raw, **kw):
        raise RuntimeError("api exploded")

    monkeypatch.setattr(capture, "extract_prediction", boom)
    resp = client.post("/capture", data={"raw_text": "quote"})
    assert resp.status_code == 502
    assert "Extraction failed" in resp.text
    assert "api exploded" in resp.text


def test_capture_sanitizes_unknown_enums(client, db, monkeypatch):
    monkeypatch.setattr(capture, "is_configured", lambda: True)
    monkeypatch.setattr(
        capture,
        "extract_prediction",
        lambda raw, **kw: _extracted(category="astrology", source_type="carrier pigeon"),
    )
    resp = client.post("/capture", data={"raw_text": "quote"})
    assert resp.status_code == 200
    # Falls back to "other" for both selects rather than injecting unknown values
    assert "astrology" not in resp.text
    assert "carrier pigeon" not in resp.text
