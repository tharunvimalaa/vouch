"""Choose the testing procedure and the score WITHOUT the pool receipts.

Procedure: compared on simulated documents whose true risk is known, so validity is checked
exactly. Score: repeated cross-validation on the 100 score_fit receipts.
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binom

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.evaluation import aurc, extract_all, predict_all, wrong_records
from vouch.models.tagger import TokenTagger
from vouch.models.train import pick_device
from vouch.risk.control import first_count
from vouch.risk.score import BoostedScore, FusionScore, StumpScore

N, DELTA, TRIALS = 200, 0.10, 1000


def grid_counts(n: int, n_min: int, size: int) -> np.ndarray:
    """Acceptance counts spaced evenly in log scale; uses no labels."""
    return np.unique(np.geomspace(n_min, n, size).round().astype(int))


def choose(errors: np.ndarray, alpha: float, method: str) -> int:
    """Number of top-scoring documents certified (0 if none)."""
    n = len(errors)
    n_min = math.ceil(math.log(DELTA) / math.log1p(-alpha))
    if n_min > n:
        return 0
    kind, _, size = method.partition("-")
    if kind == "sequence":
        start = first_count(int(size), alpha, DELTA)
        if start > n:
            return 0
        counts = np.arange(start, n + 1)
    else:
        counts = grid_counts(n, n_min, int(size))
    p = binom.cdf(errors[counts - 1], counts, alpha)
    if kind == "sequence":
        failed = p > DELTA
        k = int(failed.argmax()) if failed.any() else len(p)
        return int(counts[k - 1]) if k else 0
    passing = np.flatnonzero(p <= DELTA / len(counts))
    return int(counts[passing[-1]]) if passing.size else 0


def simulate() -> list[dict[str, float | str]]:
    """Error probability falls from ``top`` risk at score 0 to ``floor`` at score 1."""
    rng = np.random.default_rng(0)
    rows: list[dict[str, float | str]] = []
    for floor in (0.0, 0.01, 0.02):
        for alpha in (0.05, 0.10):
            tally: dict[str, list[tuple[float, bool]]] = {}
            for _ in range(TRIALS):
                s = np.sort(rng.random(N))[::-1]
                errors = np.cumsum(rng.random(N) < floor + 0.9 * (1 - s) ** 4)
                for method in (
                    "sequence-0",
                    "sequence-1",
                    "sequence-2",
                    "sequence-3",
                    "sequence-4",
                    "grid-5",
                    "grid-15",
                ):
                    k = choose(errors, alpha, method)
                    t = s[k - 1] if k else 1.0
                    true_risk = floor + 0.9 * (1 - t) ** 4 / 5  # mean over score >= t
                    tally.setdefault(method, []).append(
                        (1 - t if k else 0.0, k > 0 and true_risk > alpha)
                    )
            for method, out in tally.items():
                rows.append(
                    {
                        "floor": floor,
                        "alpha": alpha,
                        "method": method,
                        "coverage": float(np.mean([c for c, _ in out])),
                        "violations": float(np.mean([v for _, v in out])),
                    }
                )
    return rows


def compare_scores() -> dict[str, dict[str, float]]:
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    fit = [docs[i] for i in splits["score_fit"]]
    results: dict[str, dict[str, float]] = {}
    for seed in range(3):
        tagger = TokenTagger(settings.artifacts_dir / "runs" / f"full-{seed}", device=pick_device())
        items = extract_all(fit, predict_all(tagger, fit), "ocr")
        wrong = wrong_records(fit, items)
        found: dict[str, list[float]] = {
            "min_field_prob": [],
            "fusion": [],
            "boosted": [],
            "stumps": [],
        }
        for repeat in range(10):
            order = np.random.default_rng(repeat).permutation(len(fit))
            held = {k: np.zeros(len(fit)) for k in found}
            for fold in np.array_split(order, 5):
                train = np.setdiff1d(order, fold)
                a, b = [items[i] for i in train], [items[i] for i in fold]
                held["fusion"][fold] = FusionScore().fit(a, wrong[train]).score(b)
                held["boosted"][fold] = BoostedScore().fit(a, wrong[train]).score(b)
                held["stumps"][fold] = StumpScore().fit(a, wrong[train]).score(b)
                held["min_field_prob"][fold] = [
                    e.signals["min_field_prob"] if e.postable else 0.0 for e in b
                ]
            for k, s in held.items():
                found[k].append(aurc(s, wrong))
        results[f"seed_{seed}"] = {k: float(np.mean(v)) for k, v in found.items()}
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        procedures, scores = pool.submit(simulate), pool.submit(compare_scores)
        report = {"procedures": procedures.result(), "score_cv_aurc": scores.result()}
    for row in report["procedures"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    print(report["score_cv_aurc"])
    (Settings().results_dir / "design.json").write_text(json.dumps(report, indent=2))
