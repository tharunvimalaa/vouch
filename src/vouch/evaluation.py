"""Shared measurement code for all experiments."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.stats import beta

from vouch.config import POSTING_FIELDS
from vouch.data.records import magnitudes, records_match
from vouch.data.schema import Document, Word
from vouch.extraction import Extraction, analyse
from vouch.models.tagger import Extractor
from vouch.risk.control import evaluate


def predict_all(
    extractor: Extractor, docs: list[Document], source: str = "ocr", cache: Path | None = None
) -> list[np.ndarray]:
    """Word probabilities for every document, optionally cached on disk."""
    if cache is not None and cache.exists():
        with np.load(cache) as stored:
            if all(d.id in stored for d in docs):
                return [stored[d.id] for d in docs]
    probs = [extractor.predict(words_of(d, source), d.width, d.height) for d in docs]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{d.id: p for d, p in zip(docs, probs, strict=True)})  # type: ignore[arg-type]
    return probs


def words_of(doc: Document, source: str) -> list[Word]:
    return doc.ocr_words if source == "ocr" else doc.words


def extract_all(docs: list[Document], probs: list[np.ndarray], source: str) -> list[Extraction]:
    return [
        analyse(words_of(d, source), p, d.width, d.height) for d, p in zip(docs, probs, strict=True)
    ]


def wrong_records(docs: list[Document], items: list[Extraction]) -> np.ndarray:
    return np.array(
        [not records_match(d.record, e.record) for d, e in zip(docs, items, strict=True)]
    )


def field_metrics(
    docs: list[Document], items: list[Extraction], fields: Iterable[str] = POSTING_FIELDS
) -> dict[str, float]:
    """Micro precision, recall and F1 over (field, amount) pairs."""
    tp = fp = fn = 0
    for doc, item in zip(docs, items, strict=True):
        for name in fields:
            gold, found = set(magnitudes(doc.record[name])), set(magnitudes(item.record[name]))
            tp += len(gold & found)
            fp += len(found - gold)
            fn += len(gold - found)
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def binomial_ci(successes: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a proportion."""
    if total == 0:
        return 0.0, 1.0
    tail = (1 - level) / 2
    low = beta.ppf(tail, successes, total - successes + 1) if successes else 0.0
    high = beta.ppf(1 - tail, successes + 1, total - successes) if successes < total else 1.0
    return float(low), float(high)


def aurc(scores: np.ndarray, wrong: np.ndarray) -> float:
    """Area under the risk-coverage curve; lower is better."""
    ordered = wrong[np.argsort(-scores, kind="stable")]
    return float((np.cumsum(ordered) / np.arange(1, len(ordered) + 1)).mean())


def confidence(items: list[Extraction]) -> np.ndarray:
    return np.array([e.signals["min_field_prob"] if e.postable else 0.0 for e in items])


def sums_agree(items: list[Extraction]) -> np.ndarray:
    """At least one arithmetic check passes and none fails."""
    checks = [[e.signals[k] for k in ("sum_check", "cash_check", "items_check")] for e in items]
    return np.array(
        [
            float(e.postable and max(c) > 0 and min(c) >= 0)
            for e, c in zip(items, checks, strict=True)
        ]
    )


def policy_row(
    policy: str, scores: np.ndarray, wrong: np.ndarray, threshold: float
) -> dict[str, object]:
    out = evaluate(scores, wrong, threshold)
    n = len(wrong)
    return {
        "policy": policy,
        "threshold": threshold if np.isfinite(threshold) else None,
        "posted": out.accepted,
        "wrong": out.errors,
        "coverage": out.coverage,
        "coverage_ci": binomial_ci(out.accepted, n),
        "risk": out.risk,
        "risk_ci": binomial_ci(out.errors, out.accepted),
    }
