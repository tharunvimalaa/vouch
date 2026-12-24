"""Which order should thresholds be tested in? Uses simulations and the old pool only.

Every candidate is valid Learn-then-Test: its order depends only on the score-fitting
receipts, never on calibration receipts. They differ in how often they give up early.

``strict_first``  strict to loose from a very small group (the rule that failed confirmation)
``learned_start`` start at the threshold that looks safest on the score-fitting receipts
``learned_order`` test every threshold in order of how safe it looks there
``three_starts``  strict to loose from three starting sizes, each with a third of delta
``bonferroni``    ten thresholds, each with a tenth of delta
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binom

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.evaluation import confidence, extract_all, predict_all, wrong_records
from vouch.models.tagger import TokenTagger
from vouch.models.train import pick_device
from vouch.risk.control import threshold_grid
from vouch.risk.score import StumpScore, cross_fitted_scores

ALPHAS, DELTA, N, REF = (0.05, 0.10, 0.15, 0.20), 0.10, 200, 100
RULES = ("strict_first", "learned_start", "learned_order", "three_starts", "bonferroni")
SIMULATIONS, RESPLITS = 1000, 300


def counts(
    scores: np.ndarray, wrong: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="stable")
    errors = np.concatenate([[0], np.cumsum(wrong[order])])
    accepted = np.searchsorted(-scores[order], -grid, side="right")
    return accepted, errors[accepted]


def choose(rule: str, calib: tuple, ref: tuple, alpha: float) -> float:
    """Threshold for a rule, or infinity."""
    strict_first = threshold_grid(ref[0], len(calib[0]), alpha, DELTA)[::-1]
    size = len(strict_first)
    k, e = counts(*calib, strict_first)
    p = binom.cdf(e, k, alpha)
    ref_k, ref_e = counts(*ref, strict_first)
    ref_p = binom.cdf(ref_e, ref_k, alpha)

    def walk(order: np.ndarray, level: float) -> np.ndarray:
        failed = p[order] > level
        return order[: int(failed.argmax()) if failed.any() else len(order)]

    if rule == "strict_first":
        passed = walk(np.arange(size), DELTA)
    elif rule == "learned_start":
        passed = walk(np.arange(int(ref_p.argmin()), size), DELTA)
    elif rule == "learned_order":
        passed = walk(np.argsort(ref_p, kind="stable"), DELTA)
    elif rule == "three_starts":
        starts = (0, size // 3, size // 2)
        passed = np.concatenate([walk(np.arange(s, size), DELTA / 3) for s in starts])
    else:
        chosen = np.unique(np.linspace(0, size - 1, 10).astype(int))
        passed = chosen[p[chosen] <= DELTA / len(chosen)]
    return float(strict_first[passed.max()]) if len(passed) else float("inf")


WORLDS = {
    "easy": lambda s: 0.9 * (1 - s) ** 4,
    "noisy top": lambda s: 0.02 + 0.9 * (1 - s) ** 4,
    "worst at the top": lambda s: np.where(s > 0.9, 0.15, 0.02 + 0.5 * (1 - s) ** 3),
    "bump below the top": lambda s: np.where((s > 0.5) & (s < 0.6), 0.5, 0.01),
}


def simulate(alpha: float) -> list[dict[str, object]]:
    rng = np.random.default_rng(3)
    grid = np.sort(np.random.default_rng(4).random(100_000))[::-1]
    worlds = {**WORLDS, "just over the limit": lambda s: np.full_like(s, 1.1 * alpha)}
    rows = []
    for name, shape in worlds.items():
        true_risk = np.cumsum(shape(grid)) / np.arange(1, len(grid) + 1)
        coverage = {r: [] for r in RULES}
        violated = dict.fromkeys(RULES, 0)
        for _ in range(SIMULATIONS):
            s, r = rng.random(N), rng.random(REF)
            calib, ref = (s, rng.random(N) < shape(s)), (r, rng.random(REF) < shape(r))
            for rule in RULES:
                t = choose(rule, calib, ref, alpha)
                at = int(np.searchsorted(-grid, -t, side="right"))
                coverage[rule].append(at / len(grid))
                violated[rule] += bool(at and true_risk[at - 1] > alpha)
        for rule in RULES:
            rows.append(
                {
                    "world": name,
                    "alpha": alpha,
                    "rule": rule,
                    "coverage": float(np.mean(coverage[rule])),
                    "nothing": float(np.mean(np.array(coverage[rule]) == 0)),
                    "violations": violated[rule] / SIMULATIONS,
                }
            )
    return rows


def old_pool(seed: int) -> list[dict[str, object]]:
    settings = Settings()
    docs, splits = load_processed(settings.data_dir)
    fit, pool = ([docs[i] for i in splits[k]] for k in ("score_fit", "pool"))
    tagger = TokenTagger(settings.artifacts_dir / "runs" / f"full-{seed}", device=pick_device())
    fit_items = extract_all(fit, predict_all(tagger, fit), "ocr")
    pool_items = extract_all(pool, predict_all(tagger, pool), "ocr")
    fit_wrong, wrong = wrong_records(fit, fit_items), wrong_records(pool, pool_items)
    sources = {
        "Vouch": (
            StumpScore().fit(fit_items, fit_wrong).score(pool_items),
            cross_fitted_scores(fit_items, fit_wrong),
        ),
        "confidence": (confidence(pool_items), confidence(fit_items)),
    }
    rng = np.random.default_rng(7)
    orders = [rng.permutation(len(pool)) for _ in range(RESPLITS)]
    rows = []
    for source, (scores, reference) in sources.items():
        for alpha in ALPHAS:
            for rule in RULES:
                covered, posted, errors = [], 0, 0
                for order in orders:
                    c, h = order[:N], order[N:]
                    t = choose(rule, (scores[c], wrong[c]), (reference, fit_wrong), alpha)
                    accept = scores[h] >= t
                    covered.append(accept.mean())
                    posted += accept.sum()
                    errors += (accept & wrong[h]).sum()
                rows.append(
                    {
                        "seed": seed,
                        "score": source,
                        "alpha": alpha,
                        "rule": rule,
                        "coverage": float(np.mean(covered)),
                        "nothing": float(np.mean(np.array(covered) == 0)),
                        "pooled_risk": float(errors / posted) if posted else 0.0,
                    }
                )
    return rows


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        simulated = [r for rows in pool.map(simulate, ALPHAS) for r in rows]
        measured = [r for rows in pool.map(old_pool, range(3)) for r in rows]
    path = Settings().results_dir / "rule_study.json"
    path.write_text(json.dumps({"simulated": simulated, "old_pool": measured}, indent=2))
    for rule in RULES:
        sim = [r for r in simulated if r["rule"] == rule]
        print(f"{rule:14} max violations {max(r['violations'] for r in sim):.3f}", end="")
        for alpha in ALPHAS:
            a = [r["coverage"] for r in sim if r["alpha"] == alpha]
            b = [r for r in measured if r["rule"] == rule and r["alpha"] == alpha]
            v = [r for r in b if r["score"] == "Vouch"]
            c = [r["coverage"] for r in b if r["score"] == "confidence"]
            none, risk = (np.mean([r[k] for r in v]) for k in ("nothing", "pooled_risk"))
            cov = np.mean([r["coverage"] for r in v])
            print(
                f" | {alpha:.2f} sim {np.mean(a):.2f} pool {cov:.2f} none {none:.2f}"
                f" risk {risk:.3f} conf {np.mean(c):.2f}",
                end="",
            )
        print()


if __name__ == "__main__":
    main()
