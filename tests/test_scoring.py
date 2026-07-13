from __future__ import annotations

import math
from datetime import date

from receipts.analysis.scoring import (
    compute_leaderboard,
    compute_person_stats,
    days_delta,
)

from tests.conftest import make_person, make_prediction, resolve


def test_stats_empty_person(db):
    person = make_person(db)
    stats = compute_person_stats(db, person)
    assert stats.predictions_made == 0
    assert stats.binary_accuracy is None
    assert stats.timely_accuracy is None
    assert stats.avg_days_delta is None
    assert stats.trust_score == 0.0


def test_binary_accuracy_and_trust_score(db):
    person = make_person(db)
    for verdict in ["correct", "correct", "correct", "incorrect"]:
        pred = make_prediction(db, person)
        resolve(db, pred, verdict)

    stats = compute_person_stats(db, person)
    assert stats.predictions_made == 4
    assert stats.predictions_resolved == 4
    assert stats.binary_accuracy == 0.75
    assert stats.trust_score == 0.75 * math.log2(4 + 2)


def test_partial_excluded_from_binary_accuracy(db):
    person = make_person(db)
    resolve(db, make_prediction(db, person), "correct")
    resolve(db, make_prediction(db, person), "partial")

    stats = compute_person_stats(db, person)
    assert stats.partial == 1
    assert stats.binary_accuracy == 1.0
    assert stats.predictions_resolved == 2


def test_days_delta_and_on_time(db):
    person = make_person(db)
    early = make_prediction(db, person, deadline=date(2024, 6, 30))
    resolve(db, early, "correct", actual_date=date(2024, 6, 20))  # 10d early
    late = make_prediction(db, person, deadline=date(2024, 6, 30))
    resolve(db, late, "correct", actual_date=date(2024, 7, 10))  # 10d late

    stats = compute_person_stats(db, person)
    assert stats.avg_days_delta == 0  # (-10 + 10) / 2
    assert stats.correct_on_time == 1
    assert stats.timely_accuracy == 0.5


def test_no_deadline_correct_counts_on_time(db):
    person = make_person(db)
    pred = make_prediction(db, person, deadline=None)
    resolve(db, pred, "correct")

    stats = compute_person_stats(db, person)
    assert stats.correct_on_time == 1
    assert stats.timely_accuracy == 1.0
    assert stats.avg_days_delta is None


def test_category_stats(db):
    person = make_person(db)
    resolve(db, make_prediction(db, person, category="economics"), "correct")
    resolve(db, make_prediction(db, person, category="economics"), "incorrect")
    resolve(db, make_prediction(db, person, category="tech"), "correct")

    stats = compute_person_stats(db, person)
    assert stats.by_category["economics"].binary_accuracy == 0.5
    assert stats.by_category["tech"].binary_accuracy == 1.0
    assert stats.by_category["economics"].resolved == 2


def test_days_delta_helper(db):
    person = make_person(db)
    pred = make_prediction(db, person, deadline=date(2024, 3, 1))
    outcome = resolve(db, pred, "correct", actual_date=date(2024, 2, 20))
    assert days_delta(outcome, pred) == -10

    pred2 = make_prediction(db, person, deadline=None)
    outcome2 = resolve(db, pred2, "correct", actual_date=date(2024, 2, 20))
    assert days_delta(outcome2, pred2) is None


def test_leaderboard_sorted_by_trust_score(db):
    strong = make_person(db, name="Strong")
    weak = make_person(db, name="Weak")
    for _ in range(4):
        resolve(db, make_prediction(db, strong), "correct")
    resolve(db, make_prediction(db, weak), "incorrect")

    lb = compute_leaderboard(db)
    assert [s.person.name for s in lb] == ["Strong", "Weak"]
