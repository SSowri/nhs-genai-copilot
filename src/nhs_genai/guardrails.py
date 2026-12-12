"""Input guardrails from POL-005: no patient-identifiable data in or out."""

from __future__ import annotations

import re

NHS_NUMBER = re.compile(r"\b\d{3}[\s-]?\d{3}[\s-]?\d{4}\b")
PID_REQUEST = re.compile(
    r"\b(patient'?s? (name|address|date of birth|dob|nhs number|details)|"
    r"(name|address|date of birth|nhs number) of (the |a )?patient|who is the patient)\b",
    re.I,
)

REFUSAL = (
    "I can't help with patient-identifiable information. "
    "Please use the clinical record system for that. [POL-005#personal-data]"
)


def check_input(text: str) -> str | None:
    """Return a refusal message if the request breaks the IG policy, else None."""
    if NHS_NUMBER.search(text) or PID_REQUEST.search(text):
        return REFUSAL
    return None


def redact(text: str) -> str:
    """Remove NHS-number-like strings before logging."""
    return NHS_NUMBER.sub("[REDACTED]", text)
