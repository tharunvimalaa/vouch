"""Label-free check that recent documents still look like the calibration documents.

The certificate only holds for documents exchangeable with the calibration set. Correctness
is unknown at run time, so the monitor compares distributions of quantities that are known:
OCR confidence and the score. An alarm means "recalibrate", not "the model is wrong".

The service checks after every document, so a per-check significance level would raise false
alarms again and again. The alarm level is instead set by simulation so that a whole stream of
``HORIZON`` in-distribution documents raises any alarm with probability ``FALSE_ALARM``.
"""

from dataclasses import dataclass

import numpy as np

STATISTICS = ("mean_ocr_conf", "min_field_ocr_conf", "score")
HORIZON = 500
FALSE_ALARM = 0.05


@dataclass(frozen=True)
class DriftReport:
    ready: bool
    alarm: bool
    window: int
    distances: dict[str, float]  # Kolmogorov-Smirnov distance to the calibration set, 0 to 1
    alarm_level: float


def ks_distances(reference: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """KS distance between ``reference`` and every row of ``windows``."""
    reference, windows = np.sort(reference), np.sort(windows, axis=1)
    n, w = len(reference), windows.shape[1]
    ranks = np.arange(1, w + 1)
    # Window values at or below / strictly below each value; tied values share a count.
    ends = np.where(np.diff(windows, axis=1, append=np.inf) > 0, ranks, w)
    at_or_below = np.minimum.accumulate(ends[:, ::-1], axis=1)[:, ::-1]
    starts = np.where(np.diff(windows, axis=1, prepend=-np.inf) > 0, ranks - 1, 0)
    below = np.maximum.accumulate(starts, axis=1)
    # Between window values only the reference moves, so its extremes sit at these points.
    after = np.abs(np.searchsorted(reference, windows, side="right") / n - at_or_below / w)
    before = np.abs(np.searchsorted(reference, windows, side="left") / n - below / w)
    return np.asarray(np.maximum(after, before).max(axis=1))


def stream_peaks(
    reference: dict[str, np.ndarray], stream: dict[str, np.ndarray], window: int
) -> np.ndarray:
    """Largest distance over the statistics at each position with a full window."""
    each = [
        ks_distances(reference[k], np.lib.stride_tricks.sliding_window_view(stream[k], window))
        for k in STATISTICS
    ]
    return np.asarray(np.max(each, axis=0))


def calibrate_alarm(
    reference: dict[str, np.ndarray], window: int, streams: int = 300, seed: int = 0
) -> float:
    """Alarm level exceeded at least once by ``FALSE_ALARM`` of in-distribution streams.

    The reference is resampled too, because it is itself only a sample of normal documents.
    """
    rng = np.random.default_rng(seed)
    n = len(reference[STATISTICS[0]])
    peaks = []
    for _ in range(streams):
        rows, stream = rng.integers(0, n, n), rng.integers(0, n, HORIZON)
        peaks.append(
            stream_peaks(
                {k: reference[k][rows] for k in STATISTICS},
                {k: reference[k][stream] for k in STATISTICS},
                window,
            ).max()
        )
    return float(np.quantile(peaks, 1 - FALSE_ALARM))


class DriftMonitor:
    def __init__(
        self, reference: dict[str, list[float]], window: int = 50, alarm_level: float | None = None
    ) -> None:
        missing = set(STATISTICS) - set(reference)
        if missing:
            raise ValueError(f"reference lacks {sorted(missing)}")
        self.reference = {k: np.asarray(reference[k], float) for k in STATISTICS}
        self.window = window
        self.alarm_level = (
            calibrate_alarm(self.reference, window) if alarm_level is None else alarm_level
        )

    def check(self, recent: dict[str, list[float]]) -> DriftReport:
        size = min(len(recent[k]) for k in STATISTICS)
        if size < self.window:
            return DriftReport(False, False, size, {}, self.alarm_level)
        distances = {
            k: float(ks_distances(self.reference[k], np.array([recent[k][-self.window :]]))[0])
            for k in STATISTICS
        }
        alarm = max(distances.values()) > self.alarm_level
        return DriftReport(True, alarm, self.window, distances, self.alarm_level)
