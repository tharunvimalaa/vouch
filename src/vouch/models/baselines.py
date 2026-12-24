"""Two non-transformer baselines behind the same ``predict`` interface as the tagger."""

import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from vouch.config import LABEL_TO_ID, LABELS
from vouch.data.amounts import parse_amount
from vouch.data.records import group_rows
from vouch.data.schema import Document, Word

# Order matters: the first pattern that matches a row wins.
_KEYWORDS = (
    ("sub_total.subtotal_price", r"sub\s*-?\s*t(o)?t(a)?l"),
    ("sub_total.service_price", r"service|servis|svc"),
    ("sub_total.tax_price", r"tax|pb1|ppn|pajak|vat"),
    ("sub_total.discount_price", r"disc|diskon|potongan"),
    ("total.changeprice", r"change|kembali"),
    ("total.cashprice", r"cash|tunai|bayar"),
    ("total.menuqty_cnt", r"qty|item"),
    ("total.total_price", r"total|amount|jumlah|due"),
)


def _rightmost_amount(row: list[Word]) -> int | None:
    for i in range(len(row) - 1, -1, -1):
        if re.search(r"\d", row[i].text) and parse_amount(row[i].text) is not None:
            return i
    return None


class RulesExtractor:
    """Keyword on a printed row, rightmost number on the same row."""

    def predict(self, words: list[Word], width: int, height: int) -> np.ndarray:
        probs = np.zeros((len(words), len(LABELS)))
        probs[:, 0] = 1.0
        position = {id(w): i for i, w in enumerate(words)}
        found: set[str] = set()
        for row in group_rows(words):
            text = " ".join(w.text for w in row).lower()
            field = next((f for f, p in _KEYWORDS if re.search(p, text)), None)
            index = _rightmost_amount(row)
            if field is None or field in found or index is None:
                continue
            found.add(field)
            i = position[id(row[index])]
            probs[i] = 0.0
            probs[i, LABEL_TO_ID[field]] = 1.0
        return probs


def word_features(words: list[Word], width: int, height: int) -> np.ndarray:
    """Hand-built layout and row-context features for each word."""
    position = {id(w): i for i, w in enumerate(words)}
    amounts = [parse_amount(w.text) for w in words]
    money = sorted({abs(a) for a in amounts if a is not None and abs(a) >= 100})
    out = np.zeros((len(words), 14 + 2 * len(_KEYWORDS)), dtype=np.float32)
    rows = group_rows(words)
    previous = ""
    for row_number, row in enumerate(rows):
        text = " ".join(w.text for w in row).lower()
        for column, word in enumerate(row):
            i = position[id(word)]
            x0, y0, x1, y1 = word.box
            amount = amounts[i]
            magnitude = abs(amount) if amount is not None else -1.0
            digits = sum(c.isdigit() for c in word.text)
            out[i, :14] = [
                x0 / width,
                y0 / height,
                x1 / width,
                (y1 - y0) / height,
                row_number / len(rows),
                column,
                len(row) - column - 1,
                len(word.text),
                digits / max(len(word.text), 1),
                float(bool(re.search(r"\d[.,]\d{3}", word.text))),
                float(np.log1p(magnitude)) if magnitude >= 0 else -1.0,
                money.index(magnitude) / len(money) if magnitude in money else -1.0,
                float(magnitude == money[-1]) if money else 0.0,
                sum(magnitude == abs(a) for a in amounts if a is not None),
            ]
            for k, (_, pattern) in enumerate(_KEYWORDS):
                out[i, 14 + k] = bool(re.search(pattern, text))
                out[i, 14 + len(_KEYWORDS) + k] = bool(re.search(pattern, previous))
        previous = text
    return out


class BoostedExtractor:
    def __init__(self, seed: int = 0) -> None:
        # Rare classes make multiclass boosting diverge at higher learning rates (0.08 for 200
        # rounds scored 45% on its own training words), hence the heavy regularisation.
        self.model = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            min_samples_leaf=50,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, docs: list[Document]) -> "BoostedExtractor":
        x, y = [], []
        for doc in docs:
            for words in (doc.words, doc.ocr_words):
                if words:
                    x.append(word_features(words, doc.width, doc.height))
                    y += [LABEL_TO_ID[w.label] for w in words]
        self.model.fit(np.vstack(x), y)
        return self

    def predict(self, words: list[Word], width: int, height: int) -> np.ndarray:
        probs = np.zeros((len(words), len(LABELS)))
        if words:
            probs[:, self.model.classes_] = self.model.predict_proba(
                word_features(words, width, height)
            )
        return probs
