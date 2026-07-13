from __future__ import annotations

from datetime import date, timedelta

from receipts.tasks import expire_pending

from tests.conftest import make_person, make_prediction


def test_expire_pending_marks_past_deadlines(db):
    person = make_person(db)
    past = make_prediction(db, person, deadline=date.today() - timedelta(days=1))
    future = make_prediction(db, person, deadline=date.today() + timedelta(days=1))
    no_deadline = make_prediction(db, person, deadline=None)
    resolved = make_prediction(
        db, person, deadline=date.today() - timedelta(days=1), status="correct"
    )

    count = expire_pending(db)
    assert count == 1
    db.expire_all()
    assert past.status == "expired"
    assert future.status == "pending"
    assert no_deadline.status == "pending"
    assert resolved.status == "correct"


def test_expire_pending_idempotent(db):
    person = make_person(db)
    make_prediction(db, person, deadline=date.today() - timedelta(days=5))
    assert expire_pending(db) == 1
    assert expire_pending(db) == 0
