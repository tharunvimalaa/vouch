"""Give OCR words the label of the annotated value they cover."""

from dataclasses import replace

from vouch.data.records import same_row
from vouch.data.schema import Word


def covered_fraction(inner: Word, outer: Word) -> float:
    """Share of ``inner``'s width inside ``outer``, or 0 if they are on different rows.

    OCR boxes are often taller than annotated ones, so height only decides the row.
    """
    if not same_row(inner, outer):
        return 0.0
    a, b = inner.box, outer.box
    width = min(a[2], b[2]) - max(a[0], b[0])
    return max(width, 0.0) / (a[2] - a[0]) if a[2] > a[0] else 0.0


def align(ocr_words: list[Word], gold_words: list[Word]) -> list[Word]:
    labelled = [g for g in gold_words if g.label != "O"]
    out = []
    for word in ocr_words:
        best = max(labelled, key=lambda g: covered_fraction(word, g), default=None)
        label = best.label if best and covered_fraction(word, best) >= 0.5 else "O"
        out.append(replace(word, label=label))
    return out
