"""Choose the score threshold above which a document may be posted without review.

Rules, from weakest to strongest statement:

* ``empirical`` - error rate on calibration data is at most alpha. No guarantee.
* ``add_one``   - (errors + 1) / (accepted + 1) <= alpha. A finite-sample correction that
  targets the *expected* risk; it is a heuristic for selective risk, not a certificate.
* ``sequential`` - exact binomial tests from strict to loose, stopping at the first failure, with
  the calibration scores themselves as thresholds. Held in every simulation, but the published
  proof assumes thresholds fixed in advance. Kept for comparison.
* ``certified`` - the same tests on a grid fixed before calibration (Learn-then-Test,
  Angelopoulos et al., 2021): with probability at least 1 - delta over calibration draws,
  P(wrong | accepted) <= alpha. This is the deployed rule; see ``certify``.

All rules assume calibration and future documents are exchangeable. Degraded images or a new
receipt layout break that assumption; see ``vouch.monitoring``.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

Rule = Literal["empirical", "add_one", "sequential", "certified"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.integer]


@dataclass(frozen=True)
class Selection:
    rule: Rule
    alpha: float
    delta: float
    threshold: float  # inf means "accept nothing"
    coverage: float  # fraction of calibration documents accepted
    calib_risk: float  # error rate among accepted calibration documents
    n_calib: int


@dataclass(frozen=True)
class Outcome:
    coverage: float
    risk: float  # 0 when nothing is accepted
    accepted: int
    errors: int


def binomial_pvalue(errors: int, accepted: int, alpha: float) -> float:
    """p-value for H0: true risk > alpha, having seen ``errors`` among ``accepted``."""
    return float(binom.cdf(errors, accepted, alpha))


@lru_cache
def first_count(spare_errors: int, alpha: float, delta: float) -> int:
    """Smallest accepted count that still passes the test with ``spare_errors`` errors.

    Starting the test sequence at the zero-error count means one unlucky error among the
    highest scores ends it. Starting later trades certainty on tiny sets for robustness.
    """
    n = spare_errors + 1
    while binom.cdf(spare_errors, n, alpha) > delta:
        n += 1
    return n


def _candidates(scores: FloatArray, wrong: BoolArray) -> tuple[FloatArray, IntArray, IntArray]:
    """Distinct thresholds (strictest first) with accepted and error counts at each."""
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    errors = np.cumsum(wrong[order])
    last_of_tie = np.append(ordered[1:] != ordered[:-1], True)  # ties move together
    idx = np.flatnonzero(last_of_tie)
    return ordered[idx], idx + 1, errors[idx]


def select_threshold(
    scores: FloatArray, wrong: BoolArray, alpha: float, delta: float, rule: Rule = "sequential"
) -> Selection:
    scores = np.asarray(scores, dtype=float)
    wrong = np.asarray(wrong, dtype=bool)
    if scores.shape != wrong.shape or scores.ndim != 1:
        raise ValueError("scores and wrong must be 1-D arrays of equal length")
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("alpha and delta must be in (0, 1)")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")

    thresholds, accepted, errors = _candidates(scores, wrong)
    best: int | None = None
    if rule == "certified":
        raise ValueError("use certify(), which needs reference scores for its grid")
    if rule == "sequential":
        # One spare error at the first test; chosen by simulation in scripts/design_study.py.
        # Depends on alpha and delta only, never on calibration labels.
        start = first_count(1, alpha, delta)
        testable = np.flatnonzero(accepted >= start)
        failed = binom.cdf(errors[testable], accepted[testable], alpha) > delta
        passed = int(failed.argmax()) if failed.any() else len(testable)
        best = int(testable[passed - 1]) if passed else None
    else:
        extra = 1 if rule == "add_one" else 0
        passing = np.flatnonzero((errors + extra) / (accepted + extra) <= alpha)
        best = int(passing[-1]) if passing.size else None

    n = len(scores)
    if best is None:
        return Selection(rule, alpha, delta, math.inf, 0.0, 0.0, n)
    # Never lower the threshold below a tested value: that would extrapolate the certificate.
    threshold = float(thresholds[best])
    return Selection(
        rule,
        alpha,
        delta,
        threshold,
        float(accepted[best] / n),
        float(errors[best] / accepted[best]),
        n,
    )


def select_on_grid(
    scores: FloatArray, wrong: BoolArray, grid: FloatArray, alpha: float, delta: float
) -> Selection:
    """Certified rule with thresholds fixed before calibration (Learn-then-Test as proved).

    ``grid`` must not depend on the calibration documents. Each threshold t is a fixed
    hypothesis "risk above t exceeds alpha". Given how many documents score at least t, the
    errors among them are exactly binomial, so each p-value is valid. Testing from strict to
    loose and stopping at the first failure keeps the chance of any false claim below delta,
    whatever the shape of the error rate and whether or not the model is calibrated.
    """
    scores, wrong = np.asarray(scores, dtype=float), np.asarray(wrong, dtype=bool)
    if scores.shape != wrong.shape or scores.ndim != 1:
        raise ValueError("scores and wrong must be 1-D arrays of equal length")
    order = np.argsort(-scores, kind="stable")
    cumulative = np.concatenate([[0], np.cumsum(wrong[order])])
    strict_first = np.sort(np.asarray(grid, dtype=float))[::-1]
    accepted = np.searchsorted(-scores[order], -strict_first, side="right")
    errors = cumulative[accepted]
    failed = binom.cdf(errors, accepted, alpha) > delta
    passed = int(failed.argmax()) if failed.any() else len(failed)
    n = len(scores)
    if passed == 0:
        return Selection("certified", alpha, delta, math.inf, 0.0, 0.0, n)
    k, e = int(accepted[passed - 1]), int(errors[passed - 1])
    threshold = float(strict_first[passed - 1])
    return Selection("certified", alpha, delta, threshold, k / n, e / k, n)


def threshold_grid(
    reference: FloatArray, n_calib: int, alpha: float, delta: float, size: int = 40
) -> FloatArray:
    """Thresholds at quantiles of scores from documents that are NOT used for calibration.

    The strictest accepts about as many documents as a passing test with one error needs.
    """
    start = min(1.1 * first_count(1, alpha, delta) / n_calib, 1.0)
    return np.unique(np.quantile(reference, 1 - np.linspace(start, 1, size)))


def certify(
    scores: FloatArray,
    wrong: BoolArray,
    reference: FloatArray,
    alpha: float,
    delta: float,
    reference_wrong: BoolArray | None = None,
) -> Selection:
    """Deployed rule: ``select_on_grid`` with everything about the grid set by ``reference``.

    With ``reference_wrong``, testing starts at the threshold that looks safest there. Without
    it, testing starts from a very small group, where two unlucky errors end it: that version
    failed the confirmation study and is kept so that the study can be repeated.
    """
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("alpha and delta must be in (0, 1)")
    grid = threshold_grid(reference, len(scores), alpha, delta)
    if reference_wrong is not None:
        if len(reference_wrong) != len(reference):
            raise ValueError("reference and reference_wrong must have equal length")
        above = np.asarray(reference)[None, :] >= grid[:, None]
        errors = (above & np.asarray(reference_wrong, dtype=bool)).sum(axis=1)
        pvalues = binom.cdf(errors, above.sum(axis=1), alpha)
        # The grid ascends; on ties prefer the strictest threshold.
        safest = len(grid) - 1 - int(pvalues[::-1].argmin())
        grid = grid[: safest + 1]
    return select_on_grid(scores, wrong, grid, alpha, delta)


def evaluate(scores: FloatArray, wrong: BoolArray, threshold: float) -> Outcome:
    accept = np.asarray(scores) >= threshold
    accepted = int(accept.sum())
    errors = int(np.asarray(wrong)[accept].sum())
    return Outcome(
        accepted / len(accept) if len(accept) else 0.0,
        errors / accepted if accepted else 0.0,
        accepted,
        errors,
    )
