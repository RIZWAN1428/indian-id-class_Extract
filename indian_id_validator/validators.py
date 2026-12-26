"""Format and checksum validators for extracted Indian ID fields."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Verhoeff tables for 12-digit Aadhaar checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_VOTER_RE = re.compile(r"^[A-Z]{3}[0-9]{7}$")
_PASSPORT_CODE_RE = re.compile(r"^[A-Z][0-9]{7}$")
_DL_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[0-9A-Z]{9,13}$")
_DATE_RE = re.compile(r"\b(0?[1-9]|[12][0-9]|3[01])[/\-](0?[1-9]|1[0-2])[/\-]((?:19|20)\d{2})\b")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")


@dataclass(frozen=True)
class FieldValidation:
    """Result of validating a single extracted field."""

    is_valid: bool | None
    normalized: str | None = None
    rule: str | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "normalized": self.normalized,
            "rule": self.rule,
            "message": self.message,
        }


def verhoeff_is_valid(digits: str) -> bool:
    """Validate a numeric string using the Verhoeff checksum algorithm."""
    if not digits.isdigit():
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def _validate_aadhaar(text: str) -> FieldValidation:
    digits = re.sub(r"\D", "", text)
    if len(digits) != 12:
        return FieldValidation(
            is_valid=False,
            normalized=digits or None,
            rule="aadhaar_12_digits_verhoeff",
            message=f"Expected 12 digits, found {len(digits)}.",
        )
    if digits[0] in {"0", "1"}:
        return FieldValidation(
            is_valid=False,
            normalized=f"{digits[:4]} {digits[4:8]} {digits[8:]}",
            rule="aadhaar_12_digits_verhoeff",
            message="Aadhaar number cannot start with 0 or 1.",
        )
    valid = verhoeff_is_valid(digits)
    return FieldValidation(
        is_valid=valid,
        normalized=f"{digits[:4]} {digits[4:8]} {digits[8:]}",
        rule="aadhaar_12_digits_verhoeff",
        message="Valid Aadhaar Verhoeff checksum." if valid else "Failed Verhoeff checksum.",
    )


def _validate_pan(text: str) -> FieldValidation:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    valid = bool(_PAN_RE.match(cleaned))
    return FieldValidation(
        is_valid=valid,
        normalized=cleaned or None,
        rule="pan_format",
        message="Valid PAN format." if valid else "Expected format AAAAA9999A.",
    )


def _validate_voter_id(text: str) -> FieldValidation:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    valid = bool(_VOTER_RE.match(cleaned))
    return FieldValidation(
        is_valid=valid,
        normalized=cleaned or None,
        rule="epic_format",
        message="Valid EPIC format." if valid else "Expected 3 letters followed by 7 digits.",
    )


def _validate_passport_code(text: str) -> FieldValidation:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    valid = bool(_PASSPORT_CODE_RE.match(cleaned))
    return FieldValidation(
        is_valid=valid,
        normalized=cleaned or None,
        rule="indian_passport_number",
        message="Valid Indian passport number format." if valid else "Expected 1 letter + 7 digits.",
    )


def _validate_dl_no(text: str) -> FieldValidation:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    valid = bool(_DL_RE.match(cleaned))
    return FieldValidation(
        is_valid=valid,
        normalized=cleaned or None,
        rule="indian_dl_format",
        message="Valid Indian DL number format." if valid else "Did not match standard state/RTO DL pattern.",
    )


def _validate_date(text: str) -> FieldValidation:
    cleaned = text.strip()
    match = _DATE_RE.search(cleaned)
    if match:
        day, month, year = match.groups()
        return FieldValidation(
            is_valid=True,
            normalized=f"{int(day):02d}/{int(month):02d}/{year}",
            rule="date_ddmmyyyy",
            message="Valid date format.",
        )
    if _YEAR_RE.match(cleaned):
        return FieldValidation(
            is_valid=True,
            normalized=cleaned,
            rule="year_only",
            message="Valid 4-digit year.",
        )
    return FieldValidation(
        is_valid=False,
        normalized=cleaned or None,
        rule="date_ddmmyyyy",
        message="Could not parse DD/MM/YYYY date or YYYY year.",
    )


def _validate_gender(text: str) -> FieldValidation:
    token = re.sub(r"[^A-Za-z]", "", text).upper()
    if token in {"M", "MALE"}:
        return FieldValidation(is_valid=True, normalized="MALE", rule="gender", message="Valid gender.")
    if token in {"F", "FEMALE"}:
        return FieldValidation(is_valid=True, normalized="FEMALE", rule="gender", message="Valid gender.")
    if token in {"T", "TRANSGENDER", "OTHER"}:
        return FieldValidation(is_valid=True, normalized="TRANSGENDER", rule="gender", message="Valid gender.")
    return FieldValidation(
        is_valid=False,
        normalized=token or None,
        rule="gender",
        message="Unrecognized gender token.",
    )


def _validate_mrz(text: str, line_index: int) -> FieldValidation:
    cleaned = re.sub(r"\s+", "", text).upper()
    valid = len(cleaned) == 44 and (line_index != 1 or cleaned.startswith("P<"))
    return FieldValidation(
        is_valid=valid,
        normalized=cleaned or None,
        rule=f"icao_td3_mrz{line_index}",
        message="Valid TD3 MRZ line length." if valid else f"Expected 44-char MRZ line, got {len(cleaned)}.",
    )


_FIELD_VALIDATORS = {
    "aadhaar": _validate_aadhaar,
    "aadhaar_number": _validate_aadhaar,
    "pan": _validate_pan,
    "voter id": _validate_voter_id,
    "code": _validate_passport_code,
    "dl no": _validate_dl_no,
    "dob": _validate_date,
    "doi": _validate_date,
    "exp": _validate_date,
    "date of issue": _validate_date,
    "gender": _validate_gender,
    "mrz1": lambda txt: _validate_mrz(txt, 1),
    "mrz2": lambda txt: _validate_mrz(txt, 2),
}


def validate_field(field_name: str, text: str) -> FieldValidation:
    """Validate an extracted field value if a domain validator exists for it."""
    if not text or text == "No text detected":
        return FieldValidation(
            is_valid=False if field_name.strip().lower() in _FIELD_VALIDATORS else None,
            normalized=None,
            rule="non_empty",
            message="No OCR text detected.",
        )
    validator = _FIELD_VALIDATORS.get(field_name.strip().lower())
    if validator is None:
        return FieldValidation(
            is_valid=None,
            normalized=text.strip(),
            rule=None,
            message="No strict format rule for this field.",
        )
    return validator(text)


def summarize_validations(validations: dict[str, FieldValidation]) -> dict[str, Any]:
    """Build an aggregate validation summary across all detected fields."""
    checked = [v for v in validations.values() if v.is_valid is not None]
    valid_count = sum(1 for v in checked if v.is_valid is True)
    invalid_count = sum(1 for v in checked if v.is_valid is False)
    return {
        "checked_fields": len(checked),
        "valid_fields": valid_count,
        "invalid_fields": invalid_count,
        "all_checked_valid": len(checked) > 0 and invalid_count == 0,
    }
