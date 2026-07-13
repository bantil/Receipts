from __future__ import annotations

import pytest

from tests.conftest import make_person, make_prediction


@pytest.fixture()
def auth_client(client, monkeypatch):
    monkeypatch.setenv("RECEIPTS_ADMIN_PASSWORD", "hunter2")
    return client


def test_reads_are_public(auth_client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    assert auth_client.get("/").status_code == 200
    assert auth_client.get(f"/person/{person.id}").status_code == 200
    assert auth_client.get(f"/prediction/{pred.id}").status_code == 200
    assert auth_client.get("/api/leaderboard").status_code == 200


def test_writes_redirect_to_login(auth_client, db):
    person = make_person(db)
    pred = make_prediction(db, person)
    for method, path in [
        ("get", "/add"),
        ("post", "/add"),
        ("get", "/add-person"),
        ("get", "/capture"),
        ("get", f"/resolve/{pred.id}"),
        ("post", f"/prediction/{pred.id}/delete"),
        ("post", f"/person/{person.id}/delete"),
    ]:
        resp = getattr(auth_client, method)(path)
        assert resp.status_code == 303, path
        assert resp.headers["location"].startswith("/login"), path


def test_login_wrong_password(auth_client):
    resp = auth_client.post("/login", data={"password": "nope", "next": "/add"})
    assert resp.status_code == 401
    assert "Wrong password" in resp.text


def test_login_logout_flow(auth_client):
    assert auth_client.get("/add").status_code == 303

    resp = auth_client.post("/login", data={"password": "hunter2", "next": "/add"})
    assert resp.status_code == 303
    assert resp.headers["location"] == "/add"

    assert auth_client.get("/add").status_code == 200

    resp = auth_client.post("/logout")
    assert resp.status_code == 303
    assert auth_client.get("/add").status_code == 303


def test_login_rejects_external_next(auth_client):
    resp = auth_client.post(
        "/login", data={"password": "hunter2", "next": "https://evil.example"}
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"


def test_auth_disabled_without_password(client, db):
    # Default test env has no RECEIPTS_ADMIN_PASSWORD: writes are open.
    make_person(db)
    assert client.get("/add").status_code == 200
