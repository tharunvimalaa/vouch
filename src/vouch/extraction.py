"""From word probabilities to a posting record and the signals that rate it."""

from dataclasses import dataclass, replace

import numpy as np

from vouch.config import LABEL_TO_ID, LABELS, POSTING_FIELDS
from vouch.data.records import field_spans, magnitudes
from vouch.data.schema import Word
from vouch.models.baselines import RulesExtractor

SIGNALS = (
    "min_field_prob",
    "total_prob",
    "competing_total",
    "possible_missed_field",
    "min_field_ocr_conf",
    "mean_ocr_conf",
    "sum_check",
    "cash_check",
    "items_check",
    "rules_agree",
    "conflicting_values",
    "fields_found",
)


@dataclass
class FieldValue:
    name: str
    amount: float
    prob: float
    ocr_conf: float
    boxes: list[tuple[float, float, float, float]]
    text: str


@dataclass
class Extraction:
    record: dict[str, list[float]]
    fields: list[FieldValue]
    signals: dict[str, float]

    @property
    def postable(self) -> bool:
        """Without a total there is nothing to post."""
        return bool(self.record["total.total_price"])


def _amounts(words: list[Word], label: str) -> list[float]:
    return [abs(a) for a, _ in field_spans(words, label)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 0.5 if max(abs(a), abs(b)) >= 100 else abs(a - b) < 0.005


def _sum_check(words: list[Word]) -> float:
    """+1 if total = subtotal + tax + service - discount, -1 if not, 0 if not checkable."""
    total, sub = _amounts(words, "total.total_price"), _amounts(words, "sub_total.subtotal_price")
    if not total or not sub:
        return 0.0
    expected = (
        max(sub)
        + sum(_amounts(words, "sub_total.tax_price"))
        + sum(_amounts(words, "sub_total.service_price"))
        - sum(_amounts(words, "sub_total.discount_price"))
        + sum(a for a, _ in field_spans(words, "sub_total.etc"))
    )
    # Some receipts print tax as already included in the subtotal.
    return 1.0 if _close(expected, max(total)) or _close(max(sub), max(total)) else -1.0


def _cash_check(words: list[Word]) -> float:
    total, cash = _amounts(words, "total.total_price"), _amounts(words, "total.cashprice")
    change = _amounts(words, "total.changeprice")
    if not total or not cash:
        return 0.0
    return 1.0 if _close(max(cash) - (max(change) if change else 0.0), max(total)) else -1.0


def _items_check(words: list[Word]) -> float:
    items = _amounts(words, "menu.price")
    targets = _amounts(words, "sub_total.subtotal_price") or _amounts(words, "total.total_price")
    if not items or not targets:
        return 0.0
    value = sum(items) + sum(_amounts(words, "menu.sub.price"))
    return 1.0 if any(_close(v, max(targets)) for v in (value, sum(items))) else -1.0


def analyse(words: list[Word], probs: np.ndarray, width: int, height: int) -> Extraction:
    predicted = [
        replace(w, label=LABELS[int(k)]) for w, k in zip(words, probs.argmax(1), strict=True)
    ]
    index = {id(w): i for i, w in enumerate(predicted)}

    fields: list[FieldValue] = []
    used: set[int] = set()
    for name in POSTING_FIELDS:
        for amount, row in field_spans(predicted, name):
            ids = [index[id(w)] for w in row]
            used.update(ids)
            fields.append(
                FieldValue(
                    name,
                    amount,
                    float(min(probs[i, LABEL_TO_ID[name]] for i in ids)),
                    float(min(w.conf for w in row)),
                    [w.box for w in row],
                    " ".join(w.text for w in row),
                )
            )
    record = {n: sorted({f.amount for f in fields if f.name == n}) for n in POSTING_FIELDS}

    total_column = LABEL_TO_ID["total.total_price"]
    total_values = magnitudes(record["total.total_price"])
    competing = [probs[i, total_column] for i in range(len(words)) if i not in used]
    posting_columns = [LABEL_TO_ID[n] for n in POSTING_FIELDS]
    missed = [probs[i, posting_columns].sum() for i in range(len(words)) if i not in used]

    rule_probs = RulesExtractor().predict(words, width, height)
    rule_total = [
        abs(a)
        for a, _ in field_spans(
            [
                replace(w, label=LABELS[int(k)])
                for w, k in zip(words, rule_probs.argmax(1), strict=True)
            ],
            "total.total_price",
        )
    ]
    agree = 0.0
    if rule_total and total_values:
        agree = 1.0 if rule_total[0] in total_values else -1.0

    signals = {
        "min_field_prob": min((f.prob for f in fields), default=0.0),
        "total_prob": min((f.prob for f in fields if f.name == "total.total_price"), default=0.0),
        "competing_total": float(max(competing, default=0.0)),
        "possible_missed_field": float(min(max(missed, default=0.0), 1.0)),
        "min_field_ocr_conf": min((f.ocr_conf for f in fields), default=0.0),
        "mean_ocr_conf": float(np.mean([w.conf for w in words])) if words else 0.0,
        "sum_check": _sum_check(predicted),
        "cash_check": _cash_check(predicted),
        "items_check": _items_check(predicted),
        "rules_agree": agree,
        "conflicting_values": float(any(len(magnitudes(v)) > 1 for v in record.values())),
        "fields_found": float(sum(bool(v) for v in record.values())),
    }
    return Extraction(record, fields, signals)
