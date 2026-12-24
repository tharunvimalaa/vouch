"""How often does the monitor cry wolf, how fast does it react, and what slips through first?

Receipts are replayed as a stream and checked after every one, as the service does. The pool is
treated as the population: every reference and every stream is a fresh draw from it, and each
reference sets its own alarm level.
Run scripts/shift_study.py first.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vouch.config import Settings
from vouch.evaluation import binomial_ci
from vouch.monitoring.drift import FALSE_ALARM, HORIZON, STATISTICS, calibrate_alarm, stream_peaks
from vouch.risk.policy import Policy

BEFORE, AFTER = 100, 300
REFERENCES, STREAMS, SHIFT_TRIALS = 40, 20, 100


def per_check_level(n: int, window: int) -> float:
    """The first version's rule: a KS test at 1%, Bonferroni-corrected over the statistics."""
    level = 0.01 / len(STATISTICS)
    return float(np.sqrt(-np.log(level / 2) / 2) * np.sqrt((n + window) / (n * window)))


def study(window: int) -> dict[str, object]:
    settings = Settings()
    stored = dict(np.load(settings.results_dir / "shift_signals.npz"))
    policy = Policy.load(settings.model_dir / "policy.json")
    threshold = policy.certificate(settings.alpha, settings.delta).threshold
    names = sorted({k.split("/")[0] for k in stored} - {"clean"})
    clean = {k: stored[f"clean/{k}"] for k in STATISTICS}
    n = len(clean["score"])
    rng = np.random.default_rng(window)
    old = per_check_level(n, window)
    monitors, false_new, false_old = [], 0, 0
    for i in range(REFERENCES):
        rows_drawn = rng.integers(0, n, n)
        reference = {k: v[rows_drawn] for k, v in clean.items()}
        level = calibrate_alarm(reference, window, streams=200, seed=i)
        monitors.append((reference, level))
        for _ in range(STREAMS):
            draw = rng.integers(0, n, HORIZON)
            peak = stream_peaks(reference, {k: v[draw] for k, v in clean.items()}, window).max()
            false_new += peak > level
            false_old += peak > old
    trials = REFERENCES * STREAMS
    result: dict[str, object] = {
        "window": window,
        "alarm_level": float(np.mean([level for _, level in monitors])),
        "false_alarm_streams": false_new / trials,
        "false_alarm_ci": binomial_ci(false_new, trials),
        "first_version_false_alarm_streams": false_old / trials,
        "first_version_ci": binomial_ci(false_old, trials),
    }
    rows = []
    for name in names:
        for share in (0.25, 0.5, 1.0):
            delays, slipped = [], []
            for trial in range(SHIFT_TRIALS):
                reference, level = monitors[trial % len(monitors)]
                draw = rng.integers(0, n, BEFORE + AFTER)
                bad = np.arange(BEFORE + AFTER) >= BEFORE
                bad &= rng.random(BEFORE + AFTER) < share
                keys = (*STATISTICS, "wrong")
                stream = {
                    k: np.where(bad, stored[f"{name}/{k}"][draw], stored[f"clean/{k}"][draw])
                    for k in keys
                }
                peaks = stream_peaks(reference, stream, window)
                # Position i of ``peaks`` covers receipts i .. i + window - 1.
                late = np.flatnonzero(peaks[BEFORE - window + 1 :] > level)
                delay = int(late[0]) + 1 if late.size else AFTER + 1
                delays.append(delay)
                seen = slice(BEFORE, BEFORE + min(delay, AFTER))
                posted = stream["score"][seen] >= threshold
                slipped.append(int((posted & stream["wrong"][seen].astype(bool)).sum()))
            d = np.array(delays)
            rows.append(
                {
                    "condition": name,
                    "share_degraded": share,
                    "detected_within_100": float((d <= 100).mean()),
                    "detected_within_300": float((d <= AFTER).mean()),
                    "median_delay": float(np.median(d)) if np.median(d) <= AFTER else None,
                    "mean_wrong_posted_before_alarm": float(np.mean(slipped)),
                }
            )
    result["shifts"] = rows
    return result


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(study, (25, 50, 100)))
    for r in results:
        print({k: v for k, v in r.items() if k != "shifts"})
    report = {"horizon": HORIZON, "target": FALSE_ALARM, "windows": results}
    (Settings().results_dir / "drift.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
