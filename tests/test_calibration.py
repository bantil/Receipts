from __future__ import annotations

import pytest

from receipts.analysis.scoring import compute_person_stats

from tests.conftest import make_person, make_prediction, resolve


def test_brier_score_basic(db):
    person = make_person(db)
    # 80% confident and correct: (0.8 - 1)^2 = 0.04
    resolve(db, make_prediction(db, person, confidence_pct=80), "correct")
    # 80% confident and incorrect: (0.8 - 0)^2 = 0.64
    resolve(db, make_prediction(db, person, confidence_pct=80), "incorrect")

    stats = compute_person_stats(db, person)
    assert stats.brier_score == pytest.approx((0.04 + 0.64) / 2)


def test_brier_ignores_partials_and_missing_confidence(db):
    person = make_person(db)
    resolve(db, make_prediction(db, person, confidence_pct=90), "partial")
    resolve(db, make_prediction(db, person, confidence_pct=None), "correct")

    stats = compute_person_stats(db, person)
    assert stats.brier_score is None
    assert not stats.has_calibration_data


def test_calibration_bins(db):
    person = make_person(db)
    # Two predictions in the 80-100 bin: one correct, one incorrect
    resolve(db, make_prediction(db, person, confidence_pct=90), "correct")
    resolve(db, make_prediction(db, person, confidence_pct=85), "incorrect")
    # One in the 0-20 bin
    resolve(db, make_prediction(db, person, confidence_pct=10), "incorrect")
    # Boundary: 100% lands in the top bin, not out of range
    resolve(db, make_prediction(db, person, confidence_pct=100), "correct")

    stats = compute_person_stats(db, person)
    top = stats.calibration_bins[4]
    bottom = stats.calibration_bins[0]
    assert top.count == 3
    assert top.correct == 2
    assert top.actual_rate == pytest.approx(2 / 3)
    assert top.avg_confidence == pytest.approx((90 + 85 + 100) / 3)
    assert bottom.count == 1
    assert bottom.actual_rate == 0.0
    assert stats.calibration_bins[1].count == 0
    assert stats.has_calibration_data


def test_api_leaderboard_includes_brier(client, db):
    person = make_person(db)
    resolve(db, make_prediction(db, person, confidence_pct=100), "correct")
    data = client.get("/api/leaderboard").json()
    assert data[0]["brier_score"] == 0.0
