import numpy as np
import pytest
from scipy.stats import ks_2samp

from vouch.monitoring.drift import FALSE_ALARM, STATISTICS, DriftMonitor, ks_distances, stream_peaks

LEVEL = 0.4  # fixed where calibration is not what is being tested


def _stats(rng: np.random.Generator, n: int, shift: float = 0.0) -> dict[str, list[float]]:
    return {k: (rng.normal(0, 1, n) - shift).tolist() for k in STATISTICS}


@pytest.mark.parametrize("decimals", [8, 1, 0])
def test_distance_matches_scipy_including_ties(decimals: int) -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=80).round(decimals)
    windows = rng.normal(0.3, 1.2, size=(40, 30)).round(decimals)
    expected = [ks_2samp(reference, w).statistic for w in windows]
    assert ks_distances(reference, windows) == pytest.approx(expected)


def test_waits_for_a_full_window() -> None:
    rng = np.random.default_rng(0)
    report = DriftMonitor(_stats(rng, 200), alarm_level=LEVEL).check(_stats(rng, 49, shift=5))
    assert not report.ready and not report.alarm


def test_false_alarms_are_controlled_over_a_whole_stream() -> None:
    """The service checks after every document, so this is the rate that users experience."""
    rng = np.random.default_rng(0)
    monitor = DriftMonitor(_stats(rng, 200))
    alarms = 0
    for _ in range(150):
        fresh = {k: rng.normal(0, 1, 200) for k in STATISTICS}
        stream = {k: rng.normal(0, 1, 500) for k in STATISTICS}
        alarms += stream_peaks(fresh, stream, 50).max() > monitor.alarm_level
    assert alarms / 150 < FALSE_ALARM + 0.05


def test_shift_is_caught() -> None:
    rng = np.random.default_rng(0)
    monitor = DriftMonitor(_stats(rng, 200), alarm_level=LEVEL)
    assert np.mean([monitor.check(_stats(rng, 50, 1.5)).alarm for _ in range(50)]) > 0.95


def test_only_the_latest_window_counts() -> None:
    rng = np.random.default_rng(1)
    old, new = _stats(rng, 100, shift=5), _stats(rng, 50)
    recent = {k: old[k] + new[k] for k in STATISTICS}
    assert not DriftMonitor(_stats(rng, 200), alarm_level=LEVEL).check(recent).alarm


def test_incomplete_reference_is_rejected() -> None:
    with pytest.raises(ValueError):
        DriftMonitor({"score": [0.0]})
