from __future__ import annotations

from datetime import date

from sqlalchemy.orm import Session

from receipts.db.models import Prediction


def expire_pending(session: Session) -> int:
    """Mark past-deadline pending predictions as expired. Returns count."""
    today = date.today()
    expired = (
        session.query(Prediction)
        .filter(
            Prediction.status == "pending",
            Prediction.deadline.isnot(None),
            Prediction.deadline < today,
        )
        .all()
    )
    for pred in expired:
        pred.status = "expired"
    session.commit()
    return len(expired)
