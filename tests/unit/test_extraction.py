import numpy as np
import pytest

from vouch.config import LABEL_TO_ID, LABELS
from vouch.data.schema import Word
from vouch.extraction import SIGNALS, analyse
from vouch.models.baselines import RulesExtractor
from vouch.risk.score import FusionScore, StumpScore


def _receipt(total: str = "66.000") -> tuple[list[Word], np.ndarray]:
    rows = [
        ("Subtotal", "60.000", "sub_total.subtotal_price"),
        ("Tax", "6.000", "sub_total.tax_price"),
        ("Total", total, "total.total_price"),
        ("Cash", "100.000", "total.cashprice"),
        ("Change", "34.000", "total.changeprice"),
    ]
    words, ids = [], []
    for i, (caption, value, label) in enumerate(rows):
        y = 20.0 * i
        words += [Word(caption, (0, y, 60, y + 10)), Word(value, (100, y, 160, y + 10), 0.99)]
        ids += [0, LABEL_TO_ID[label]]
    probs = np.full((len(words), len(LABELS)), 0.05 / (len(LABELS) - 1))
    probs[np.arange(len(words)), ids] = 0.95
    return words, probs


def test_arithmetic_signals_confirm_a_consistent_receipt() -> None:
    item = analyse(*_receipt(), 200, 200)
    assert item.record["total.total_price"] == [66000]
    assert item.signals["sum_check"] == item.signals["cash_check"] == 1
    assert item.signals["rules_agree"] == 1
    assert item.signals["min_field_prob"] == pytest.approx(0.95)
    assert set(item.signals) == set(SIGNALS)


def test_misread_total_fails_the_arithmetic() -> None:
    item = analyse(*_receipt("86.000"), 200, 200)
    assert item.signals["sum_check"] == item.signals["cash_check"] == -1


def test_no_words_goes_to_review() -> None:
    item = analyse([], np.zeros((0, len(LABELS))), 100, 100)
    assert not item.postable
    good, bad = analyse(*_receipt(), 200, 200), analyse(*_receipt("86.000"), 200, 200)
    score = FusionScore().fit([good, bad] * 10, np.array([False, True] * 10))
    values = score.score([item, good, bad])
    assert values[0] == 0.0
    assert values[1] > values[2]


@pytest.mark.parametrize("kind", [FusionScore, StumpScore])
def test_scores_round_trip_and_explain_themselves(kind: type) -> None:
    good, bad = analyse(*_receipt(), 200, 200), analyse(*_receipt("86.000"), 200, 200)
    score = kind().fit([good, bad] * 10, np.array([False, True] * 10))
    copy = kind.from_json(score.to_json())
    assert copy.score([good]) == pytest.approx(score.score([good]))
    logit = sum(score.contributions(good).values()) + score.intercept
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(score.score([good])[0])


def test_rules_baseline_does_not_confuse_subtotal_with_total() -> None:
    words, _ = _receipt()
    labels = [LABELS[i] for i in RulesExtractor().predict(words, 200, 200).argmax(1)]
    assert labels[1] == "sub_total.subtotal_price"
    assert labels[5] == "total.total_price"


def test_stumps_match_sklearn() -> None:
    from sklearn.ensemble import GradientBoostingClassifier

    from vouch.risk.score import matrix

    rng = np.random.default_rng(0)
    items = [analyse(*_receipt(t), 200, 200) for t in ("66.000", "86.000")] * 30
    for item in items:
        item.signals = {k: float(rng.random()) for k in SIGNALS}
    wrong = rng.random(60) < 0.4
    reference = GradientBoostingClassifier(
        max_depth=1, n_estimators=100, learning_rate=0.05, min_samples_leaf=5, random_state=0
    ).fit(matrix(items), ~wrong)
    ours = StumpScore().fit(items, wrong).score(items)
    assert ours == pytest.approx(reference.predict_proba(matrix(items))[:, 1])


def test_boosted_baseline_learns_its_training_words() -> None:
    """Guards against a diverged baseline, which would flatter the main model."""
    from vouch.data.schema import Document
    from vouch.models.baselines import BoostedExtractor

    words, probs = _receipt()
    for word, k in zip(words, probs.argmax(1), strict=True):
        word.label = LABELS[int(k)]
    docs = [Document(str(i), "fit", 200, 200, words) for i in range(120)]
    predicted = BoostedExtractor().fit(docs).predict(words, 200, 200).argmax(1)
    assert (predicted == probs.argmax(1)).mean() == 1.0
