"""Parse printed money amounts.

Receipts in CORD use "." or "," as a thousands separator, and OCR swaps the two, so the
separator character cannot be trusted. A trailing group of one or two digits is read as a
decimal part; groups of three digits are thousands.
"""

import re

_BODY = re.compile(r"\d[\d.,]*")
_DECIMAL = re.compile(r"[.,](\d{1,2})$")


def parse_amount(text: str) -> float | None:
    """Return the signed value of the first amount in ``text``, or None if there is none."""
    cleaned = re.sub(r"(?i)rp\.?", " ", text).replace(" ", "")
    cleaned = re.sub(r"[.,]-$", "", cleaned)  # "12.500,-"
    match = _BODY.search(cleaned)
    if match is None:
        return None
    prefix = cleaned[: match.start()]
    body = match.group().rstrip(".,")
    negative = "-" in prefix or ("(" in prefix and ")" in cleaned[match.end() :])
    fraction = 0.0
    if decimal := _DECIMAL.search(body):
        fraction = int(decimal.group(1)) / 10 ** len(decimal.group(1))
        body = body[: decimal.start()]
    value = int(re.sub(r"\D", "", body) or 0) + fraction
    return -value if negative and value else value
