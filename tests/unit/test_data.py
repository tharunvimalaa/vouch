from vouch.data.cord import parse_annotation
from vouch.data.records import posting_record, records_match
from vouch.data.schema import Word
from vouch.ocr.align import align
from vouch.ocr.engine import merge_fragments


def _quad(x0: int, y0: int, x1: int, y1: int) -> dict[str, int]:
    return {"x1": x0, "y1": y0, "x2": x1, "y2": y0, "x3": x1, "y3": y1, "x4": x0, "y4": y1}


def test_caption_words_are_not_values() -> None:
    annotation = {
        "valid_line": [
            {
                "category": "total.total_price",
                "words": [
                    {"text": "TOTAL", "is_key": 1, "quad": _quad(0, 0, 50, 10)},
                    {"text": "60.000", "is_key": 0, "quad": _quad(100, 0, 160, 10)},
                ],
            }
        ]
    }
    words = parse_annotation(annotation, 200, 100)
    assert [w.label for w in words] == ["O", "total.total_price"]
    assert posting_record(words)["total.total_price"] == [60000]


def test_discount_sign_is_ignored_but_missing_fields_are_not() -> None:
    gold = {"total.total_price": [10.0], "sub_total.discount_price": [-5.0]}
    assert records_match(gold, {"total.total_price": [10.0], "sub_total.discount_price": [5.0]})
    assert not records_match(gold, {"total.total_price": [10.0]})


def test_split_letters_are_rejoined_but_columns_are_not() -> None:
    pieces = [
        Word("TOT", (0, 0, 30, 20), line=0),
        Word("AL", (32, 0, 50, 20), line=0),
        Word("9", (200, 0, 210, 20), line=0),
    ]
    assert [w.text for w in merge_fragments(pieces)] == ["TOTAL", "9"]


def test_ocr_words_inherit_labels_by_overlap() -> None:
    gold = [Word("60.000", (100, 0, 160, 10), label="total.total_price")]
    ocr = [Word("60,000", (102, 1, 158, 9)), Word("TOTAL", (0, 0, 50, 10))]
    assert [w.label for w in align(ocr, gold)] == ["total.total_price", "O"]


def test_tall_ocr_box_with_currency_prefix_is_still_labelled() -> None:
    gold = [Word("19,635", (910, 1069, 1013, 1103), label="sub_total.tax_price")]
    ocr = [Word("IDR19,635", (859, 1061, 1018, 1105)), Word("9.000", (910, 1110, 1013, 1150))]
    assert [w.label for w in align(ocr, gold)] == ["sub_total.tax_price", "O"]
