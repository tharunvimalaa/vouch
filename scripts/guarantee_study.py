"""Is the certificate valid, and under which assumptions? Every world here has known true risk.

``data``  thresholds are the calibration scores themselves (what this project first used).
``fixed`` the deployed rule: thresholds and starting point come from 100 other documents, as the
          Learn-then-Test proof requires.

Synthetic worlds include ones where error is NOT decreasing in the score. The two "pool"
worlds draw calibration sets with replacement from the real pool, so the pool itself is the
population and its risk at any threshold is known exactly.
"""

import json
from collections.abc import Callable

import numpy as np
from scipy.stats import binom

from vouch.config import Settings
from vouch.evaluation import binomial_ci
from vouch.risk.control import certify, select_threshold

DELTA, N, REFERENCE, TRIALS, POPULATION = 0.10, 200, 100, 2000, 200_000

ALPHAS = (0.05, 0.10, 0.20)
WORLDS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "falling": lambda s: 0.9 * (1 - s) ** 4,
    "falling, 2% floor": lambda s: 0.02 + 0.9 * (1 - s) ** 4,
    "flat at 1.1x limit": lambda s: np.full_like(s, np.nan),  # filled in per alpha
    "worst at the top": lambda s: np.where(s > 0.9, 0.15, 0.02 + 0.5 * (1 - s) ** 3),
    "bump below the top": lambda s: np.where((s > 0.5) & (s < 0.6), 0.5, 0.01),
}


def run(scores: np.ndarray, risk: np.ndarray, alpha: float) -> dict[str, dict]:
    """``risk`` holds P(wrong) for each member of the population."""
    rng = np.random.default_rng(0)
    order = np.argsort(-scores, kind="stable")
    ranked, cumulative = scores[order], np.cumsum(risk[order])

    def truth(threshold: float) -> tuple[float, float]:
        k = int(np.searchsorted(-ranked, -threshold, side="right"))
        return (k / len(ranked), cumulative[k - 1] / k) if k else (0.0, 0.0)

    out: dict[str, dict] = {}
    for name in ("data", "fixed"):
        coverage, violations = [], 0
        for _ in range(TRIALS):
            draw = rng.integers(0, len(scores), N)
            wrong = rng.random(N) < risk[draw]
            if name == "data":
                chosen = select_threshold(scores[draw], wrong, alpha, DELTA)
            else:
                other = rng.integers(0, len(scores), REFERENCE)
                labels = rng.random(REFERENCE) < risk[other]
                chosen = certify(scores[draw], wrong, scores[other], alpha, DELTA, labels)
            covered, true_risk = truth(chosen.threshold)
            coverage.append(covered)
            violations += true_risk > alpha
        out[name] = {
            "coverage": float(np.mean(coverage)),
            "violations": violations / TRIALS,
            "violations_ci": binomial_ci(violations, TRIALS),
        }
    return out


def receipts_needed(true_risk: float, alpha: float, power: float = 0.8) -> int:
    """Posted calibration receipts needed for one test to pass with probability ``power``."""
    sizes = np.arange(1, 5001)
    allowed = binom.ppf(DELTA, sizes, alpha).astype(int)
    allowed -= binom.cdf(allowed, sizes, alpha) > DELTA  # largest count that still passes
    passes = binom.cdf(allowed, sizes, true_risk) >= power
    # Discreteness makes power saw-toothed: ask for the size after which it stays high.
    return int(np.flatnonzero(~passes)[-1]) + 2


def main() -> None:
    settings = Settings()
    rng = np.random.default_rng(1)
    rows = []
    for alpha in ALPHAS:
        worlds = {}
        for name, shape in WORLDS.items():
            s = rng.random(POPULATION)
            r = np.full_like(s, 1.1 * alpha) if name.startswith("flat") else shape(s)
            worlds[name] = (s, r)
        stored = np.load(settings.results_dir / "pool_scores.npz")
        for name in ("stumps", "min_field_prob"):
            s, w = stored[name], stored["wrong"].astype(float)
            worlds[f"pool, {name}"] = (s, w)
        for name, (s, r) in worlds.items():
            for rule, result in run(s, r, alpha).items():
                rows.append({"world": name, "alpha": alpha, "thresholds": rule, **result})
                print(
                    f"{alpha:.2f} {name:22} {rule:6} cov {result['coverage']:.3f} "
                    f"viol {result['violations']:.3f}",
                    flush=True,
                )
    needed = [
        {"alpha": a, "true_risk": r, "posted_receipts": receipts_needed(r, a)}
        for a, risks in ((0.05, (0.01, 0.02, 0.03)), (0.10, (0.02, 0.04, 0.06)))
        for r in risks
    ]
    print(needed)
    path = settings.results_dir / "guarantee.json"
    path.write_text(
        json.dumps(
            {"delta": DELTA, "n": N, "trials": TRIALS, "rows": rows, "receipts_needed": needed},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
