"""Group labelled words into field amounts. Used identically for gold and predictions."""

from vouch.config import POSTING_FIELDS
from vouch.data.amounts import parse_amount
from vouch.data.schema import Word


def same_row(a: Word, b: Word) -> bool:
    overlap = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    return overlap > 0.5 * min(a.box[3] - a.box[1], b.box[3] - b.box[1])


def group_rows(words: list[Word]) -> list[list[Word]]:
    """Cluster words that sit on one printed row, each row sorted left to right."""
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2):
        if rows and same_row(rows[-1][-1], word):
            rows[-1].append(word)
        else:
            rows.append([word])
    return [sorted(row, key=lambda w: w.box[0]) for row in rows]


def field_spans(words: list[Word], field: str) -> list[tuple[float, list[Word]]]:
    """Every (amount, words) pair carrying ``field`` as its label."""
    spans = []
    for row in group_rows([w for w in words if w.label == field]):
        amount = parse_amount("".join(w.text for w in row))
        if amount is not None:
            spans.append((amount, row))
    return spans


def posting_record(words: list[Word]) -> dict[str, list[float]]:
    """Sorted distinct amounts per posting field; a missing field is an empty list."""
    return {f: sorted({a for a, _ in field_spans(words, f)}) for f in POSTING_FIELDS}


def magnitudes(values: list[float]) -> list[float]:
    """Discounts are printed with or without a minus sign; compare the size only."""
    return sorted({abs(v) for v in values})


def records_match(a: dict[str, list[float]], b: dict[str, list[float]]) -> bool:
    return all(magnitudes(a.get(f, [])) == magnitudes(b.get(f, [])) for f in POSTING_FIELDS)
