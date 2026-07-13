from __future__ import annotations

from datetime import date
from typing import Optional

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from receipts.db.models import Base, Outcome, Person, Prediction
from receipts.db.session import get_db
from receipts.web.app import app


@pytest.fixture(autouse=True)
def _auth_disabled_by_default(monkeypatch):
    monkeypatch.delenv("RECEIPTS_ADMIN_PASSWORD", raising=False)


@pytest.fixture()
def engine(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture()
def db(session_factory):
    session = session_factory()
    yield session
    session.close()


@pytest.fixture()
def client(session_factory):
    def override_get_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    # No context manager: lifespan (background scheduler) must not run in tests.
    yield TestClient(app, follow_redirects=False)
    app.dependency_overrides.clear()


def make_person(db: Session, name: str = "Test Pundit", **kwargs) -> Person:
    person = Person(name=name, category=kwargs.pop("category", "other"), **kwargs)
    db.add(person)
    db.commit()
    return person


def make_prediction(
    db: Session,
    person: Person,
    text: str = "The market will crash.",
    made_at: date = date(2024, 1, 1),
    deadline: Optional[date] = date(2024, 12, 31),
    status: str = "pending",
    confidence_pct: Optional[float] = None,
    category: str = "economics",
) -> Prediction:
    pred = Prediction(
        person_id=person.id,
        text=text,
        source_type="other",
        made_at=made_at,
        deadline=deadline,
        category=category,
        status=status,
        confidence_pct=confidence_pct,
    )
    db.add(pred)
    db.commit()
    return pred


def resolve(
    db: Session,
    pred: Prediction,
    verdict: str,
    actual_date: Optional[date] = None,
) -> Outcome:
    outcome = Outcome(
        prediction_id=pred.id, verdict=verdict, actual_date=actual_date
    )
    db.add(outcome)
    pred.status = verdict
    db.commit()
    return outcome
