from __future__ import annotations

import logging
import os
import secrets
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from sqlalchemy import func

from receipts import capture
from receipts.analysis.scoring import compute_leaderboard, compute_person_stats, days_delta
from receipts.db.models import Outcome, Person, Prediction
from receipts.db.session import get_db, get_session
from receipts.tasks import expire_pending

logger = logging.getLogger("receipts")


def _run_expiry() -> None:
    session = get_session()
    try:
        count = expire_pending(session)
        if count:
            logger.info("Auto-expired %d prediction(s)", count)
    finally:
        session.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _run_expiry()
    scheduler = BackgroundScheduler()
    scheduler.add_job(_run_expiry, "interval", hours=1)
    scheduler.start()
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)


app = FastAPI(title="Receipts", docs_url=None, redoc_url=None, lifespan=lifespan)

_SECRET_KEY = os.environ.get("RECEIPTS_SECRET_KEY") or secrets.token_hex(32)
if not os.environ.get("RECEIPTS_SECRET_KEY"):
    logger.warning(
        "RECEIPTS_SECRET_KEY not set — using a random session key; "
        "logins will not survive server restarts."
    )
app.add_middleware(SessionMiddleware, secret_key=_SECRET_KEY)

_TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


# ---------------------------------------------------------------------------
# Auth — single-admin model. Reads are public; writes require login when
# RECEIPTS_ADMIN_PASSWORD is set. Unset password = auth disabled (local dev).
# ---------------------------------------------------------------------------

def auth_enabled() -> bool:
    return bool(os.environ.get("RECEIPTS_ADMIN_PASSWORD"))


def is_admin(request: Request) -> bool:
    return not auth_enabled() or request.session.get("is_admin") is True


class AuthRequired(Exception):
    pass


def require_admin(request: Request) -> None:
    if not is_admin(request):
        raise AuthRequired()


@app.exception_handler(AuthRequired)
async def _auth_required_handler(request: Request, exc: AuthRequired):
    return RedirectResponse(f"/login?next={request.url.path}", status_code=303)


templates.env.globals["auth_enabled"] = auth_enabled


def _safe_next(next_url: str) -> str:
    # Only allow local paths to avoid open redirects.
    if next_url.startswith("/") and not next_url.startswith("//"):
        return next_url
    return "/"


@app.get("/login", response_class=HTMLResponse)
async def login_form(request: Request, next: str = "/"):
    return templates.TemplateResponse(
        request,
        "login.html",
        {"error": None, "next": _safe_next(next)},
    )


@app.post("/login")
async def login_submit(
    request: Request,
    password: str = Form(...),
    next: str = Form("/"),
):
    expected = os.environ.get("RECEIPTS_ADMIN_PASSWORD", "")
    if not expected:
        return RedirectResponse("/", status_code=303)
    if not secrets.compare_digest(password, expected):
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": "Wrong password.", "next": _safe_next(next)},
            status_code=401,
        )
    request.session["is_admin"] = True
    return RedirectResponse(_safe_next(next), status_code=303)


@app.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)

SOURCE_TYPES = ["tweet", "article", "speech", "podcast", "interview", "book", "other"]
CATEGORIES = ["economics", "politics", "sports", "tech", "science", "other"]
PERSON_CATEGORIES = ["economist", "politician", "sports", "tech", "media", "other"]
VERDICTS = {"correct", "incorrect", "partial"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_delta(days: Optional[int]) -> Optional[str]:
    if days is None:
        return None
    if days == 0:
        return "exactly on time"
    if days < 0:
        return f"{abs(days)}d early"
    return f"{days}d late"


class FormError(Exception):
    def __init__(self, message: str):
        self.message = message


def _parse_date(value: str, label: str, required: bool = False) -> Optional[date]:
    value = value.strip()
    if not value:
        if required:
            raise FormError(f"{label} is required.")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise FormError(f"{label} must be a valid date (YYYY-MM-DD).")


def _parse_confidence(value: str) -> Optional[float]:
    value = value.strip()
    if not value:
        return None
    try:
        pct = float(value)
    except ValueError:
        raise FormError("Confidence must be a number.")
    if not 0 <= pct <= 100:
        raise FormError("Confidence must be between 0 and 100.")
    return pct


def _prediction_form_response(
    request: Request,
    db: Session,
    *,
    error: Optional[str] = None,
    info: Optional[str] = None,
    values: Optional[dict] = None,
    selected_person_id: Optional[int] = None,
    action: str = "/add",
    heading: str = "Add a Prediction",
    submit_label: str = "Save Prediction",
    status_code: int = 200,
):
    persons = db.query(Person).order_by(Person.name).all()
    return templates.TemplateResponse(
        request,
        "add.html",
        {
            "persons": persons,
            "source_types": SOURCE_TYPES,
            "categories": CATEGORIES,
            "error": error,
            "info": info,
            "values": values or {},
            "selected_person_id": selected_person_id,
            "action": action,
            "heading": heading,
            "submit_label": submit_label,
        },
        status_code=status_code,
    )


def _person_form_response(
    request: Request,
    *,
    error: Optional[str] = None,
    values: Optional[dict] = None,
    action: str = "/add-person",
    heading: str = "Add a Person",
    submit_label: str = "Add Person",
    status_code: int = 200,
):
    return templates.TemplateResponse(
        request,
        "add_person.html",
        {
            "person_categories": PERSON_CATEGORIES,
            "error": error,
            "values": values or {},
            "action": action,
            "heading": heading,
            "submit_label": submit_label,
        },
        status_code=status_code,
    )


def _apply_prediction_form(
    pred: Prediction,
    db: Session,
    *,
    person_id: int,
    text: str,
    source_type: str,
    source_url: str,
    source_description: str,
    made_at: str,
    deadline: str,
    category: str,
    confidence_pct: str,
    market_url: str,
) -> None:
    """Validate form fields and copy them onto `pred`. Raises FormError."""
    person = db.get(Person, person_id)
    if person is None:
        raise FormError("Selected person does not exist.")
    text = text.strip()
    if not text:
        raise FormError("Prediction text is required.")
    if source_type not in SOURCE_TYPES:
        raise FormError("Invalid source type.")
    if category not in CATEGORIES:
        raise FormError("Invalid category.")

    pred.person_id = person_id
    pred.text = text
    pred.source_type = source_type
    pred.source_url = source_url.strip() or None
    pred.source_description = source_description.strip() or None
    pred.made_at = _parse_date(made_at, "Date made", required=True)
    pred.deadline = _parse_date(deadline, "Deadline")
    pred.category = category
    pred.confidence_pct = _parse_confidence(confidence_pct)
    pred.market_url = market_url.strip() or None


def _prediction_form_values(form: dict) -> dict:
    """Echo submitted form values back into the template on error."""
    return {k: v for k, v in form.items()}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request, db: Session = Depends(get_db)):
    leaderboard = compute_leaderboard(db)

    today = date.today()
    recent = (
        db.query(Prediction)
        .order_by(Prediction.created_at.desc())
        .limit(10)
        .all()
    )
    expiring = (
        db.query(Prediction)
        .filter(
            Prediction.status == "pending",
            Prediction.deadline.isnot(None),
            Prediction.deadline >= today,
        )
        .order_by(Prediction.deadline.asc())
        .limit(5)
        .all()
    )
    needs_review = (
        db.query(Prediction)
        .filter(Prediction.status == "expired")
        .order_by(Prediction.deadline.asc())
        .limit(20)
        .all()
    )

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "leaderboard": leaderboard,
            "recent": recent,
            "expiring": expiring,
            "needs_review": needs_review,
            "fmt_delta": _fmt_delta,
        },
    )


@app.get("/person/{person_id}", response_class=HTMLResponse)
async def person_detail(
    request: Request,
    person_id: int,
    error: Optional[str] = None,
    db: Session = Depends(get_db),
):
    person = db.get(Person, person_id)
    if not person:
        return HTMLResponse("Person not found", status_code=404)
    stats = compute_person_stats(db, person)
    predictions = (
        db.query(Prediction)
        .filter(Prediction.person_id == person_id)
        .order_by(Prediction.made_at.desc())
        .all()
    )
    return templates.TemplateResponse(
        request,
        "person.html",
        {
            "person": person,
            "stats": stats,
            "predictions": predictions,
            "fmt_delta": _fmt_delta,
            "days_delta": days_delta,
            "error": error,
        },
    )


@app.get("/prediction/{prediction_id}", response_class=HTMLResponse)
async def prediction_detail(
    request: Request, prediction_id: int, db: Session = Depends(get_db)
):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    delta = None
    if pred.outcome:
        delta = days_delta(pred.outcome, pred)
    return templates.TemplateResponse(
        request,
        "prediction.html",
        {
            "pred": pred,
            "delta": delta,
            "fmt_delta": _fmt_delta,
        },
    )


# ---------------------------------------------------------------------------
# Add prediction
# ---------------------------------------------------------------------------

@app.get("/add", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def add_prediction_form(
    request: Request,
    person_id: Optional[int] = None,
    db: Session = Depends(get_db),
):
    return _prediction_form_response(request, db, selected_person_id=person_id)


@app.post("/add", dependencies=[Depends(require_admin)])
async def add_prediction_submit(
    request: Request,
    person_id: int = Form(...),
    text: str = Form(...),
    source_type: str = Form("other"),
    source_url: str = Form(""),
    source_description: str = Form(""),
    made_at: str = Form(...),
    deadline: str = Form(""),
    category: str = Form("other"),
    confidence_pct: str = Form(""),
    market_url: str = Form(""),
    db: Session = Depends(get_db),
):
    pred = Prediction(status="pending")
    try:
        _apply_prediction_form(
            pred,
            db,
            person_id=person_id,
            text=text,
            source_type=source_type,
            source_url=source_url,
            source_description=source_description,
            made_at=made_at,
            deadline=deadline,
            category=category,
            confidence_pct=confidence_pct,
            market_url=market_url,
        )
    except FormError as exc:
        form = await request.form()
        return _prediction_form_response(
            request,
            db,
            error=exc.message,
            values=_prediction_form_values(dict(form)),
            selected_person_id=person_id,
            status_code=400,
        )
    db.add(pred)
    db.commit()
    return RedirectResponse(f"/prediction/{pred.id}", status_code=303)


# ---------------------------------------------------------------------------
# Edit / delete prediction
# ---------------------------------------------------------------------------

@app.get("/prediction/{prediction_id}/edit", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def edit_prediction_form(
    request: Request, prediction_id: int, db: Session = Depends(get_db)
):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    values = {
        "text": pred.text,
        "source_type": pred.source_type,
        "source_url": pred.source_url or "",
        "source_description": pred.source_description or "",
        "made_at": pred.made_at.isoformat(),
        "deadline": pred.deadline.isoformat() if pred.deadline else "",
        "category": pred.category,
        "confidence_pct": "" if pred.confidence_pct is None else f"{pred.confidence_pct:g}",
        "market_url": pred.market_url or "",
    }
    return _prediction_form_response(
        request,
        db,
        values=values,
        selected_person_id=pred.person_id,
        action=f"/prediction/{prediction_id}/edit",
        heading="Edit Prediction",
        submit_label="Save Changes",
    )


@app.post("/prediction/{prediction_id}/edit", dependencies=[Depends(require_admin)])
async def edit_prediction_submit(
    request: Request,
    prediction_id: int,
    person_id: int = Form(...),
    text: str = Form(...),
    source_type: str = Form("other"),
    source_url: str = Form(""),
    source_description: str = Form(""),
    made_at: str = Form(...),
    deadline: str = Form(""),
    category: str = Form("other"),
    confidence_pct: str = Form(""),
    market_url: str = Form(""),
    db: Session = Depends(get_db),
):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    try:
        _apply_prediction_form(
            pred,
            db,
            person_id=person_id,
            text=text,
            source_type=source_type,
            source_url=source_url,
            source_description=source_description,
            made_at=made_at,
            deadline=deadline,
            category=category,
            confidence_pct=confidence_pct,
            market_url=market_url,
        )
    except FormError as exc:
        form = await request.form()
        return _prediction_form_response(
            request,
            db,
            error=exc.message,
            values=_prediction_form_values(dict(form)),
            selected_person_id=person_id,
            action=f"/prediction/{prediction_id}/edit",
            heading="Edit Prediction",
            submit_label="Save Changes",
            status_code=400,
        )
    db.commit()
    return RedirectResponse(f"/prediction/{prediction_id}", status_code=303)


@app.post("/prediction/{prediction_id}/delete", dependencies=[Depends(require_admin)])
async def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    person_id = pred.person_id
    if pred.outcome:
        db.delete(pred.outcome)
    db.delete(pred)
    db.commit()
    return RedirectResponse(f"/person/{person_id}", status_code=303)


@app.post("/prediction/{prediction_id}/unresolve", dependencies=[Depends(require_admin)])
async def unresolve_prediction(prediction_id: int, db: Session = Depends(get_db)):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    if pred.outcome:
        db.delete(pred.outcome)
    if pred.deadline and pred.deadline < date.today():
        pred.status = "expired"
    else:
        pred.status = "pending"
    db.commit()
    return RedirectResponse(f"/prediction/{prediction_id}", status_code=303)


# ---------------------------------------------------------------------------
# Add / edit / delete person
# ---------------------------------------------------------------------------

@app.get("/add-person", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def add_person_form(request: Request):
    return _person_form_response(request)


@app.post("/add-person", dependencies=[Depends(require_admin)])
async def add_person_submit(
    request: Request,
    name: str = Form(...),
    handle: str = Form(""),
    description: str = Form(""),
    category: str = Form("other"),
    db: Session = Depends(get_db),
):
    name = name.strip()
    if not name:
        return _person_form_response(
            request,
            error="Name is required.",
            values={"handle": handle, "description": description, "category": category},
            status_code=400,
        )
    if category not in PERSON_CATEGORIES:
        category = "other"
    person = Person(
        name=name,
        handle=handle.strip().lstrip("@") or None,
        description=description.strip() or None,
        category=category,
    )
    db.add(person)
    db.commit()
    return RedirectResponse(f"/person/{person.id}", status_code=303)


@app.get("/person/{person_id}/edit", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def edit_person_form(
    request: Request, person_id: int, db: Session = Depends(get_db)
):
    person = db.get(Person, person_id)
    if not person:
        return HTMLResponse("Person not found", status_code=404)
    values = {
        "name": person.name,
        "handle": person.handle or "",
        "description": person.description or "",
        "category": person.category,
    }
    return _person_form_response(
        request,
        values=values,
        action=f"/person/{person_id}/edit",
        heading="Edit Person",
        submit_label="Save Changes",
    )


@app.post("/person/{person_id}/edit", dependencies=[Depends(require_admin)])
async def edit_person_submit(
    request: Request,
    person_id: int,
    name: str = Form(...),
    handle: str = Form(""),
    description: str = Form(""),
    category: str = Form("other"),
    db: Session = Depends(get_db),
):
    person = db.get(Person, person_id)
    if not person:
        return HTMLResponse("Person not found", status_code=404)
    name = name.strip()
    if not name:
        return _person_form_response(
            request,
            error="Name is required.",
            values={"handle": handle, "description": description, "category": category},
            action=f"/person/{person_id}/edit",
            heading="Edit Person",
            submit_label="Save Changes",
            status_code=400,
        )
    person.name = name
    person.handle = handle.strip().lstrip("@") or None
    person.description = description.strip() or None
    if category in PERSON_CATEGORIES:
        person.category = category
    db.commit()
    return RedirectResponse(f"/person/{person_id}", status_code=303)


@app.post("/person/{person_id}/delete", dependencies=[Depends(require_admin)])
async def delete_person(person_id: int, db: Session = Depends(get_db)):
    person = db.get(Person, person_id)
    if not person:
        return HTMLResponse("Person not found", status_code=404)
    prediction_count = (
        db.query(Prediction).filter(Prediction.person_id == person_id).count()
    )
    if prediction_count:
        return RedirectResponse(
            f"/person/{person_id}?error=Cannot+delete:+person+has+{prediction_count}+prediction(s).+Delete+those+first.",
            status_code=303,
        )
    db.delete(person)
    db.commit()
    return RedirectResponse("/", status_code=303)


# ---------------------------------------------------------------------------
# Quick capture (Claude extraction)
# ---------------------------------------------------------------------------

def _capture_response(
    request: Request,
    *,
    error: Optional[str] = None,
    raw_text: str = "",
    status_code: int = 200,
):
    return templates.TemplateResponse(
        request,
        "capture.html",
        {
            "configured": capture.is_configured(),
            "error": error,
            "raw_text": raw_text,
        },
        status_code=status_code,
    )


@app.get("/capture", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def capture_form(request: Request):
    return _capture_response(request)


@app.post("/capture", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def capture_submit(
    request: Request,
    raw_text: str = Form(...),
    db: Session = Depends(get_db),
):
    raw = raw_text.strip()
    if not capture.is_configured():
        return _capture_response(
            request,
            error="ANTHROPIC_API_KEY is not set — quick capture is disabled.",
            raw_text=raw,
            status_code=400,
        )
    if not raw:
        return _capture_response(
            request, error="Paste some text first.", status_code=400
        )

    try:
        extracted = capture.extract_prediction(
            raw, source_types=SOURCE_TYPES, categories=CATEGORIES
        )
    except Exception as exc:  # surface API/parse failures to the user
        logger.exception("Capture extraction failed")
        return _capture_response(
            request,
            error=f"Extraction failed: {exc}",
            raw_text=raw,
            status_code=502,
        )

    person = None
    handle = (extracted.person_handle or "").strip().lstrip("@")
    if handle:
        person = (
            db.query(Person)
            .filter(func.lower(Person.handle) == handle.lower())
            .first()
        )
    name = extracted.person_name.strip()
    if person is None and name:
        person = (
            db.query(Person).filter(func.lower(Person.name) == name.lower()).first()
        )

    if person is not None:
        info = f"Matched existing person: {person.name}. Review the details below and save."
    else:
        who = name or "the person"
        info = (
            f"No existing person matched “{who}”. "
            "Add them via “+ New” first, then pick them in the dropdown before saving."
        )

    values = {
        "text": extracted.text,
        "source_type": extracted.source_type if extracted.source_type in SOURCE_TYPES else "other",
        "source_url": extracted.source_url or "",
        "source_description": "",
        "made_at": (extracted.made_at or date.today()).isoformat(),
        "deadline": extracted.deadline.isoformat() if extracted.deadline else "",
        "category": extracted.category if extracted.category in CATEGORIES else "other",
        "confidence_pct": "" if extracted.confidence_pct is None else f"{extracted.confidence_pct:g}",
        "market_url": "",
    }
    return _prediction_form_response(
        request,
        db,
        info=info,
        values=values,
        selected_person_id=person.id if person else None,
        heading="Review Captured Prediction",
    )


# ---------------------------------------------------------------------------
# Resolve / amend
# ---------------------------------------------------------------------------

@app.get("/resolve/{prediction_id}", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
async def resolve_form(
    request: Request, prediction_id: int, db: Session = Depends(get_db)
):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)
    return templates.TemplateResponse(
        request,
        "resolve.html",
        {"pred": pred, "outcome": pred.outcome, "error": None},
    )


@app.post("/resolve/{prediction_id}", dependencies=[Depends(require_admin)])
async def resolve_submit(
    request: Request,
    prediction_id: int,
    verdict: str = Form(...),
    actual_date: str = Form(""),
    evidence_url: str = Form(""),
    notes: str = Form(""),
    db: Session = Depends(get_db),
):
    pred = db.get(Prediction, prediction_id)
    if not pred:
        return HTMLResponse("Prediction not found", status_code=404)

    error = None
    parsed_date = None
    if verdict not in VERDICTS:
        error = "Verdict must be correct, incorrect, or partial."
    else:
        try:
            parsed_date = _parse_date(actual_date, "Actual date")
        except FormError as exc:
            error = exc.message

    if error:
        return templates.TemplateResponse(
            request,
            "resolve.html",
            {"pred": pred, "outcome": pred.outcome, "error": error},
            status_code=400,
        )

    outcome = pred.outcome
    if outcome is None:
        outcome = Outcome(prediction_id=prediction_id, verdict=verdict)
        db.add(outcome)
    outcome.verdict = verdict
    outcome.actual_date = parsed_date
    outcome.evidence_url = evidence_url.strip() or None
    outcome.notes = notes.strip() or None
    pred.status = verdict
    db.commit()
    return RedirectResponse(f"/prediction/{prediction_id}", status_code=303)


@app.get("/review", response_class=HTMLResponse)
async def review_queue(request: Request, db: Session = Depends(get_db)):
    needs_review = (
        db.query(Prediction)
        .filter(Prediction.status == "expired")
        .order_by(Prediction.deadline.asc())
        .all()
    )
    return templates.TemplateResponse(
        request,
        "review.html",
        {"predictions": needs_review},
    )


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------

@app.get("/api/leaderboard")
async def api_leaderboard(db: Session = Depends(get_db)):
    lb = compute_leaderboard(db)
    return JSONResponse([
        {
            "rank": i + 1,
            "id": s.person.id,
            "name": s.person.name,
            "handle": s.person.handle,
            "predictions_made": s.predictions_made,
            "predictions_resolved": s.predictions_resolved,
            "correct": s.correct,
            "incorrect": s.incorrect,
            "partial": s.partial,
            "binary_accuracy": round(s.binary_accuracy, 4) if s.binary_accuracy is not None else None,
            "timely_accuracy": round(s.timely_accuracy, 4) if s.timely_accuracy is not None else None,
            "avg_days_delta": round(s.avg_days_delta, 1) if s.avg_days_delta is not None else None,
            "brier_score": round(s.brier_score, 4) if s.brier_score is not None else None,
            "trust_score": round(s.trust_score, 4),
        }
        for i, s in enumerate(lb)
    ])


@app.get("/api/predictions")
async def api_predictions(
    person_id: Optional[int] = None,
    status: Optional[str] = None,
    category: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(Prediction)
    if person_id:
        q = q.filter(Prediction.person_id == person_id)
    if status:
        q = q.filter(Prediction.status == status)
    if category:
        q = q.filter(Prediction.category == category)
    preds = q.order_by(Prediction.created_at.desc()).limit(100).all()
    return JSONResponse([
        {
            "id": p.id,
            "person_id": p.person_id,
            "text": p.text,
            "source_type": p.source_type,
            "source_url": p.source_url,
            "made_at": p.made_at.isoformat(),
            "deadline": p.deadline.isoformat() if p.deadline else None,
            "category": p.category,
            "status": p.status,
            "confidence_pct": p.confidence_pct,
            "market_url": p.market_url,
        }
        for p in preds
    ])
