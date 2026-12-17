"""Qualification levels, lowest to highest. Used by the catalog loader and the rules engine."""

QUALIFICATION_RANK = {
    "secondary": 1,
    "technical_diploma": 2,
    "undergraduate": 3,
    "bachelor": 4,
    "master": 5,
    "phd": 6,
}

# Field-of-study codes. A program's `allowed_fields` and a visitor's `field_of_study` both use them,
# so the rules engine compares codes, never free text.
FIELD_CODES = (
    "engineering",
    "computer_science",
    "science",
    "commerce",
    "arts_humanities",
    "other",
)
