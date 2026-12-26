"""Thin VibeVoice adapter normalizing ASR output to canonical ``IntakeDraftDTO``."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class VibeVoiceIntakeDraft(BaseModel):
    transcript: str = Field(..., min_length=1)
    language: str = "en"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    suggested_intake_type: str = "general_pm"
    suggested_title: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    requires_confirmation: bool = True


def adapt_vibevoice_result(raw_result: dict[str, Any]) -> VibeVoiceIntakeDraft:
    """Convert raw VibeVoice ASR output into a confirmation-gated intake draft DTO."""
    text = str(raw_result.get("transcript") or raw_result.get("text") or "").strip()
    if not text:
        raise ValueError("VibeVoice result contains an empty transcript.")
    low = text.lower()
    if any(k in low for k in ("new app", "new project", "scaffold")):
        itype = "new_app"
    elif any(k in low for k in ("bug", "crash", "error", "fix")):
        itype = "bug"
    elif any(k in low for k in ("enhance", "feature", "improve")):
        itype = "enhancement"
    else:
        itype = "general_pm"
    return VibeVoiceIntakeDraft(
        transcript=text,
        language=str(raw_result.get("language") or "en"),
        confidence=float(raw_result.get("confidence", 1.0)),
        suggested_intake_type=itype,
        suggested_title=text.splitlines()[0][:120],
        description=text,
        requires_confirmation=True,
    )


__all__ = ["VibeVoiceIntakeDraft", "adapt_vibevoice_result"]
