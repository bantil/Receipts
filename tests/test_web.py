from __future__ import annotations

from datetime import date, timedelta

from receipts.db.models import Outcome, Person, Prediction

from tests.conftest import make_person, make_prediction, resolve


def _base_prediction_form(person_id: int, **overrides) -> dict:
    form = {
        "person_id": str(person_id),
        "text": "GDP will double by 2030.",
        "source_type": "tweet",
        "source_url": "",
        "source_description": "",
        "made_at": "2024-01-15",
        "deadline": "2030-01-01",
        "category": "economics",
        "confidence_pct": "80",
        "market_url": "",
    }
    form.update(overrides)
    return form


# ---------------------------------------------------------------------------
# Pages render
# ---------------------------------------------------------------------------

def test_index_renders_empty(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "No predictions yet" in resp.text


def test_person_and_prediction_pages(client, db):
    person = make_person(db, name="Jane Forecaster")
    pred = make_prediction(db, person)
    assert client.get(f"/person/{person.id}").status_code == 200
    assert client.get(f"/prediction/{pred.id}").status_code == 200
    assert client.get("/person/9999").status_code == 404
    assert client.get("/prediction/9999").status_code == 404


# ---------------------------------------------------------------------------
# Person CRUD
# ---------------------------------------------------------------------------

def test_add_person(client, db):
    resp = client.post(
        "/add-person",
        data={"name": "New Pundit", "handle": "@pundit", "description": "", "category": "media"},
    )
    assert resp.status_code == 303
    person = db.query(Person).filter_by(name="New Pundit").one()
    assert person.handle == "pundit"  # @ stripped
    assert resp.headers["location"] == f"/person/{person.id}"


def test_add_person_requires_name(client, db):
    resp = client.post(
        "/add-person",
        data={"name": "   ", "handle": "", "description": "", "category": "other"},
    )
    assert resp.status_code == 400
    assert "Name is required" in resp.text
    assert db.query(Person).count() == 0


def test_edit_person(client, db):
    person = make_person(db, name="Old Name")
    assert client.get(f"/person/{person.id}/edit").status_code == 200
    resp = client.post(
        f"/person/{person.id}/edit",
        data={"name": "New Name", "handle": "newhandle", "description": "bio", "category": "tech"},
    )
    assert resp.status_code == 303
    db.refresh(person)
    assert person.name == "New Name"
    assert person.handle == "newhandle"
    assert person.category == "tech"


def test_delete_person_blocked_with_predictions(client, db):
    person = make_person(db)
    make_prediction(db, person)
    resp = client.post(f"/person/{person.id}/delete")
    assert resp.status_code == 303
    assert "error=" in resp.headers["location"]
    assert db.get(Person, person.id) is not None


def test_delete_person_without_predictions(client, db):
    person = make_person(db)
    resp = client.post(f"/person/{person.id}/delete")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    db.expunge_all()
    assert db.get(Person, person.id) is None


# ---------------------------------------------------------------------------
# Prediction CRUD + validation
# ---------------------------------------------------------------------------

def test_add_prediction(client, db):
    person = make_person(db)
    resp = client.post("/add", data=_base_prediction_form(person.id))
    assert resp.status_code == 303
    pred = db.query(Prediction).one()
    assert pred.text == "GDP will double by 2030."
    assert pred.confidence_pct == 80
    assert pred.status == "pending"


def test_add_prediction_invalid_date(client, db):
    person = make_person(db)
    resp = client.post(
        "/add", data=_base_prediction_form(person.id, made_at="not-a-date")
    )
    assert resp.status_code == 400
    assert "valid date" in resp.text
    assert db.query(Prediction).count() == 0


def test_add_prediction_bad_confidence(client, db):
    person = make_person(db)
    resp = client.post(
        "/add", data=_base_prediction_form(person.id, confidence_pct="150")
    )
    assert resp.status_code == 400
    assert "between 0 and 100" in resp.text
    assert db.query(Prediction).count() == 0


def test_add_prediction_unknown_person(client, db):
    resp = client.post("/add", data=_base_prediction_form(9999))
    assert resp.status_code == 400
    assert "does not exist" in resp.text


def test_add_prediction_blank_text(client, db):
    person = make_person(db)
    resp = client.post("/add", data=_base_prediction_form(person.id, text="   "))
    assert resp.status_code == 400
    assert "required" in resp.text


def test_edit_prediction(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    assert client.get(f"/prediction/{pred.id}/edit").status_code == 200
    resp = client.post(
        f"/prediction/{pred.id}/edit",
        data=_base_prediction_form(person.id, text="Updated text", confidence_pct="55"),
    )
    assert resp.status_code == 303
    db.refresh(pred)
    assert pred.text == "Updated text"
    assert pred.confidence_pct == 55


def test_edit_prediction_invalid_data_keeps_original(client, db):
    person = make_person(db)
    pred = make_prediction(db, person, text="Original")
    resp = client.post(
        f"/prediction/{pred.id}/edit",
        data=_base_prediction_form(person.id, made_at="bogus"),
    )
    assert resp.status_code == 400
    db.expire_all()
    assert db.get(Prediction, pred.id).text == "Original"


def test_delete_prediction_with_outcome(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    resolve(db, pred, "correct")
    resp = client.post(f"/prediction/{pred.id}/delete")
    assert resp.status_code == 303
    assert db.query(Prediction).count() == 0
    assert db.query(Outcome).count() == 0


# ---------------------------------------------------------------------------
# Resolve / amend / unresolve
# ---------------------------------------------------------------------------

def test_resolve_prediction(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    resp = client.post(
        f"/resolve/{pred.id}",
        data={"verdict": "correct", "actual_date": "2024-06-01", "evidence_url": "", "notes": ""},
    )
    assert resp.status_code == 303
    db.refresh(pred)
    assert pred.status == "correct"
    assert pred.outcome.verdict == "correct"
    assert pred.outcome.actual_date == date(2024, 6, 1)


def test_resolve_twice_amends_instead_of_crashing(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    for verdict in ["correct", "incorrect"]:
        resp = client.post(
            f"/resolve/{pred.id}",
            data={"verdict": verdict, "actual_date": "", "evidence_url": "", "notes": "amended"},
        )
        assert resp.status_code == 303
    db.expire_all()
    assert db.query(Outcome).count() == 1
    pred = db.get(Prediction, pred.id)
    assert pred.status == "incorrect"
    assert pred.outcome.verdict == "incorrect"
    assert pred.outcome.notes == "amended"


def test_resolve_invalid_verdict(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    resp = client.post(
        f"/resolve/{pred.id}",
        data={"verdict": "maybe", "actual_date": "", "evidence_url": "", "notes": ""},
    )
    assert resp.status_code == 400
    assert db.query(Outcome).count() == 0


def test_resolve_invalid_date(client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    resp = client.post(
        f"/resolve/{pred.id}",
        data={"verdict": "correct", "actual_date": "junk", "evidence_url": "", "notes": ""},
    )
    assert resp.status_code == 400
    assert db.query(Outcome).count() == 0


def test_unresolve_restores_pending_or_expired(client, db):
    person = make_person(db)
    future = date.today() + timedelta(days=30)
    pred = make_prediction(db, person, deadline=future)
    resolve(db, pred, "correct")
    resp = client.post(f"/prediction/{pred.id}/unresolve")
    assert resp.status_code == 303
    db.expire_all()
    pred = db.get(Prediction, pred.id)
    assert pred.status == "pending"
    assert pred.outcome is None

    past = date.today() - timedelta(days=30)
    pred2 = make_prediction(db, person, deadline=past)
    resolve(db, pred2, "correct")
    client.post(f"/prediction/{pred2.id}/unresolve")
    db.expire_all()
    assert db.get(Prediction, pred2.id).status == "expired"


# ---------------------------------------------------------------------------
# JSON APIs
# ---------------------------------------------------------------------------

def test_api_leaderboard(client, db):
    person = make_person(db, name="API Person")
    resolve(db, make_prediction(db, person), "correct")
    data = client.get("/api/leaderboard").json()
    assert data[0]["name"] == "API Person"
    assert data[0]["binary_accuracy"] == 1.0
    assert data[0]["rank"] == 1


def test_api_predictions_filters(client, db):
    person = make_person(db)
    make_prediction(db, person, category="tech")
    make_prediction(db, person, category="economics")
    data = client.get("/api/predictions", params={"category": "tech"}).json()
    assert len(data) == 1
    assert data[0]["category"] == "tech"
