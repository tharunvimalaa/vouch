import pytest

from vouch.data.amounts import parse_amount


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("60.000", 60000),
        ("60,000", 60000),  # OCR often swaps the separator
        ("5.455", 5455),
        ("1,234,567", 1234567),
        ("Rp 12.500", 12500),
        ("Rp. 12.500", 12500),
        ("-60.000", -60000),
        ("(5.000)", -5000),
        ("9.50", 9.5),
        ("1.234,50", 1234.5),
        ("12.500,-", 12500),
        ("91000", 91000),
        ("$ 0", 0),
    ],
)
def test_parse_amount(text: str, expected: float) -> None:
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", ["", "TOTAL", "-", "..", "Rp"])
def test_non_amounts_return_none(text: str) -> None:
    assert parse_amount(text) is None
