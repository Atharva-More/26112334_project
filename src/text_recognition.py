"""
Extension 1 - handwriting recognition of name, module code, seat number and date.

Not implemented yet: every field returns None (the prescribed 'unavailable' value), so the pipeline
and the JSON schema are complete and never fail because of this module.
"""
from __future__ import annotations

FIELDS = ("name", "module_code", "seat_number", "date")


def recognise_fields(warped, layout) -> dict:
    """Return {field: str | None}. Placeholder until Extension 1 is implemented."""
    return {f: None for f in FIELDS}
