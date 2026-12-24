import numpy as np
import pytest

from vouch.risk.control import (
    Selection,
    binomial_pvalue,
    certify,
    evaluate,
    select_on_grid,
    select_threshold,
)


def certify_threshold(scores, wrong, alpha, delta) -> Selection:  # type: ignore[no-untyped-def]
    return select_threshold(scores, wrong, alpha, delta, "sequential")


def test_binomial_pvalue_matches_closed_form() -> None:
    # zero errors in n trials under risk alpha has probability (1 - alpha)^n
    assert binomial_pvalue(0, 45, 0.05) == pytest.approx(0.95**45)


def test_too_few_documents_certifies_nothing() -> None:
    scores = np.linspace(0, 1, 20)
    result = certify_threshold(scores, np.zeros(20, bool), alpha=0.05, delta=0.1)
    assert result.threshold == np.inf
    assert result.coverage == 0.0


def test_perfect_model_is_fully_accepted() -> None:
    scores = np.linspace(0, 1, 200)
    result = certify_threshold(scores, np.zeros(200, bool), alpha=0.05, delta=0.1)
    assert result.coverage == 1.0
    assert result.threshold == 0.0


def test_threshold_excludes_the_bad_region() -> None:
    scores = np.linspace(0, 1, 1000)
    wrong = scores < 0.4
    result = certify_threshold(scores, wrong, alpha=0.05, delta=0.1)
    assert 0.36 < result.threshold < 0.45


def test_ties_are_accepted_or_rejected_together() -> None:
    scores = np.array([0.9] * 100 + [0.1] * 100)
    wrong = np.array([False] * 100 + [True] * 100)
    result = certify_threshold(scores, wrong, alpha=0.05, delta=0.1)
    assert result.threshold == 0.9
    assert result.coverage == 0.5


def test_certificate_violation_rate_respects_delta() -> None:
    """Monte Carlo check of the guarantee itself with a known ground-truth risk."""
    rng = np.random.default_rng(0)
    alpha, delta, violations, trials = 0.1, 0.1, 0, 400
    for _ in range(trials):
        s = rng.random(300)
        wrong = rng.random(300) < 0.3 * (1 - s)  # P(wrong | score) = 0.3(1-s)
        t = certify_threshold(s, wrong, alpha, delta).threshold
        if np.isfinite(t):
            true_risk = 0.3 * (1 - (1 + t) / 2)  # mean of 0.3(1-s) over s >= t
            violations += true_risk > alpha
    assert violations / trials <= delta + 0.04


@pytest.mark.parametrize("rule", ["empirical", "add_one", "sequential"])
def test_rules_are_ordered_by_caution(rule: str) -> None:
    rng = np.random.default_rng(1)
    s = rng.random(400)
    wrong = rng.random(400) < 0.4 * (1 - s)
    cov = {
        r: select_threshold(s, wrong, 0.1, 0.1, r).coverage
        for r in ("empirical", "add_one", "sequential")
    }
    assert cov["empirical"] >= cov["add_one"] >= cov["sequential"]
    assert select_threshold(s, wrong, 0.1, 0.1, rule).rule == rule


def test_evaluate_reports_realised_risk() -> None:
    out = evaluate(np.array([0.9, 0.8, 0.2]), np.array([False, True, True]), 0.5)
    assert out.coverage == pytest.approx(2 / 3)
    assert out.risk == pytest.approx(0.5)


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        certify_threshold(np.zeros(3), np.zeros(2, bool), 0.1, 0.1)


@pytest.mark.parametrize(
    "risk",
    [
        lambda s: 0.9 * (1 - s) ** 4,
        lambda s: np.where(s > 0.9, 0.2, 0.02 + 0.5 * (1 - s) ** 3),  # worst at the top
        lambda s: np.full_like(s, 0.11),  # just over the limit everywhere
    ],
)
def test_deployed_rule_keeps_its_promise(risk) -> None:  # type: ignore[no-untyped-def]
    """With known true risk, false claims must stay below delta even if scores mislead."""
    rng = np.random.default_rng(0)
    alpha, delta, violations = 0.1, 0.1, 0
    s_all = np.sort(rng.random(50_000))[::-1]
    true_risk = np.cumsum(risk(s_all)) / np.arange(1, len(s_all) + 1)
    reference = rng.random(100)
    for _ in range(400):
        s = rng.random(200)
        labels = rng.random(100) < risk(reference)
        t = certify(s, rng.random(200) < risk(s), reference, alpha, delta, labels).threshold
        if np.isfinite(t):
            violations += true_risk[np.searchsorted(-s_all, -t, side="right") - 1] > alpha
    assert violations / 400 <= delta


def test_grid_rule_counts_by_hand() -> None:
    scores = np.concatenate([np.full(80, 0.9), np.full(20, 0.4)])
    wrong = np.concatenate([np.zeros(80, bool), np.ones(20, bool)])
    chosen = select_on_grid(scores, wrong, np.array([0.8, 0.3]), 0.05, 0.1)
    assert (chosen.threshold, chosen.coverage, chosen.calib_risk) == (0.8, 0.8, 0.0)


def test_empty_grid_region_certifies_nothing() -> None:
    chosen = select_on_grid(np.zeros(100), np.zeros(100, bool), np.array([0.5]), 0.05, 0.1)
    assert chosen.threshold == np.inf


def test_early_errors_do_not_end_testing_when_a_larger_group_is_safe() -> None:
    """Two errors among the top 30, none in the next 170: 1% overall, so 10% is certifiable."""
    scores = np.linspace(1, 0, 200)
    wrong = np.zeros(200, bool)
    wrong[[3, 9]] = True
    reference, labels = np.linspace(1, 0, 100), np.zeros(100, bool)
    assert certify(scores, wrong, reference, 0.1, 0.1).threshold == np.inf
    assert certify(scores, wrong, reference, 0.1, 0.1, labels).coverage > 0.9
