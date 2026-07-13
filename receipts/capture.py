"""Extract a structured prediction from pasted text using Claude."""

from __future__ import annotations

import os
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

CAPTURE_MODEL = "claude-opus-4-8"


class ExtractedPrediction(BaseModel):
    person_name: str = Field(
        description="Full name of the person who made the prediction."
    )
    person_handle: Optional[str] = Field(
        default=None,
        description="Their Twitter/X handle without the @, if present in the text.",
    )
    text: str = Field(
        description="The prediction itself, quoted as close to verbatim as possible."
    )
    made_at: Optional[date] = Field(
        default=None,
        description="Date the prediction was made, if determinable from the text.",
    )
    deadline: Optional[date] = Field(
        default=None,
        description=(
            "Date by which the prediction should be resolvable. Resolve relative "
            "phrases like 'by next year' against today's date."
        ),
    )
    category: Optional[str] = Field(
        default=None, description="One of the allowed categories, or null."
    )
    source_type: Optional[str] = Field(
        default=None, description="One of the allowed source types, or null."
    )
    confidence_pct: Optional[float] = Field(
        default=None,
        description="Stated confidence 0-100, only if the person explicitly gave one.",
    )
    source_url: Optional[str] = Field(
        default=None, description="Source URL if one appears in the text."
    )


def is_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def extract_prediction(
    raw_text: str,
    *,
    source_types: list[str],
    categories: list[str],
) -> ExtractedPrediction:
    import anthropic

    client = anthropic.Anthropic()
    system = (
        "You extract a single falsifiable prediction from pasted text (a tweet, "
        "article excerpt, interview quote, etc.) for a prediction-tracking app.\n"
        f"Today's date is {date.today().isoformat()}.\n"
        f"Allowed categories: {', '.join(categories)}.\n"
        f"Allowed source types: {', '.join(source_types)}.\n"
        "Rules:\n"
        "- Quote the prediction as close to verbatim as possible; trim surrounding fluff.\n"
        "- Only set confidence_pct if the person explicitly stated a probability.\n"
        "- Resolve relative deadlines ('by next summer', 'within 5 years') to a date.\n"
        "- If the text contains several predictions, pick the most prominent one."
    )
    response = client.messages.parse(
        model=CAPTURE_MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": raw_text}],
        output_format=ExtractedPrediction,
    )
    parsed = response.parsed_output
    if parsed is None:
        raise ValueError("Claude did not return a parseable prediction.")
    return parsed
