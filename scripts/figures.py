"""Draw every figure from the JSON in experiments/results. No numbers are typed in here."""

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vouch.config import Settings

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, RULE = "#191919", "#666666", "#dddddd"
NAMES = {
    "rules": "Keyword rules",
    "boosted_trees": "Boosted trees",
    "no_layout": "LayoutLM, no positions",
    "gold_words_only": "LayoutLM, clean text only",
    "no_augment": "LayoutLM, no augmentation",
    "full": "LayoutLM, full",
    "oracle_labels": "Perfect labels (OCR limit)",
}
CONDITIONS = {"low_resolution": "low resolution", "jpeg": "JPEG"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": RULE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.dpi": 160,
    }
)
settings = Settings()
OUT = settings.results_dir.parents[1] / "docs" / "figures"


def load(name: str) -> Any:
    return json.loads((settings.results_dir / name).read_text())


def save(fig: Any, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def percent(axis: Any) -> None:
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))


def interval(ax: Any, y: float, value: float, ci: list[float], colour: str = BLUE) -> None:
    ax.plot(ci, [y, y], color=colour, lw=2, solid_capstyle="round")
    ax.plot(value, y, "o", ms=7, color=colour, mec="white", mew=1.2)


def limit(ax: Any, at: float) -> None:
    ax.axvline(at, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=0)


def extractors() -> None:
    rows = load("extractors_paired.json")
    order = [n for n in NAMES if n in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.45 * len(order) + 1), sharey=True)
    for i, name in enumerate(order):
        r = rows[name]
        interval(axes[0], i, r["accuracy"], r["ci"], MUTED if name == "oracle_labels" else BLUE)
        if name not in ("full", "oracle_labels"):
            interval(axes[1], i, r["full_minus_this"], r["difference_ci"])
    axes[0].set_yticks(range(len(order)), [NAMES[n] for n in order], color=INK)
    axes[0].invert_yaxis()
    axes[0].set_title("Receipts with every amount right")
    axes[1].set_title("Gain of the full model over each")
    limit(axes[1], 0)
    for ax in axes:
        percent(ax.xaxis)
        ax.grid(axis="x", color=RULE, lw=0.6)
    save(fig, "extractors.png")


def risk_coverage() -> None:
    stored = np.load(settings.results_dir / "pool_scores.npz")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    n = len(stored["wrong"])
    x = np.arange(1, n + 1) / n
    for key, label, colour in (
        ("min_field_prob", "Model confidence", ORANGE),
        ("stumps", "Vouch score", BLUE),
    ):
        order = np.argsort(-stored[key], kind="stable")
        risk = np.cumsum(stored["wrong"][order]) / np.arange(1, n + 1)
        ax.plot(x, risk, color=colour, lw=2, label=label)
    for row in load("risk.json")["seed_0"]["fixed_policies"]:
        if row["policy"] == "arithmetic agrees":
            continue
        ax.plot(row["coverage"], row["risk"], "o", ms=8, color=ORANGE, mec="white", mew=1.2)
        name = row["policy"].replace("confidence > ", "above ")
        ax.annotate(
            name,
            (row["coverage"], row["risk"]),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            fontsize=9,
        )
    percent(ax.xaxis)
    percent(ax.yaxis)
    ax.set_xlabel("Share of receipts posted without review")
    ax.set_ylabel("Wrong among posted")
    ax.set_ylim(0)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Error against automation, {n} calibration-pool receipts, seed 0")
    save(fig, "risk_coverage.png")


def targets() -> None:
    """Error limit against what is posted and what goes wrong, one thin line per seed."""
    report = load("risk.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for source, label, colour in (
        ("resplits_confidence", "Model confidence", ORANGE),
        ("resplits", "Vouch score", BLUE),
    ):
        seeds = [
            [r for r in report[f"seed_{s}"][source] if r["rule"] == "certified"] for s in range(3)
        ]
        alphas = [r["alpha"] for r in seeds[0]]
        for ax, key in zip(axes, ("coverage", "pooled_risk"), strict=True):
            # Error is meaningless noise when almost nothing is posted.
            values = np.array(
                [
                    [r[key] if key == "coverage" or r["coverage"] >= 0.05 else np.nan for r in rows]
                    for rows in seeds
                ]
            )
            ax.plot(alphas, values.T, color=colour, lw=0.8, alpha=0.4)
            some = ~np.isnan(values).all(axis=0)
            mean = np.nanmean(values[:, some], axis=0)
            ax.plot(np.array(alphas)[some], mean, "o-", color=colour, lw=2, ms=5, label=label)
    axes[1].plot([0, 0.2], [0, 0.2], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    axes[1].text(0.115, 0.125, "limit", color=MUTED, ha="right")
    axes[0].set_title("Posted without review")
    axes[1].set_title("Wrong among posted")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Error limit asked for")
        percent(ax.xaxis)
        percent(ax.yaxis)
        ax.set_ylim(0)
    save(fig, "targets.png")


def confirmation() -> None:
    """Planned rule next to the one adopted after it failed, on the same receipts."""
    planned, revised = load("confirm.json"), load("confirm_followup.json")

    def pick(report: Any, policy: str, alpha: float | None = None) -> list[Any]:
        return [
            next(
                r
                for r in report[f"seed_{s}"]["policies"]
                if r["policy"] == policy and r.get("alpha") == alpha
            )
            for s in range(3)
        ]

    rows = [
        ("Post everything", pick(planned, "post everything"), MUTED),
        ("Confidence above 0.90", pick(planned, "confidence > 0.9"), MUTED),
        ("Confidence above 0.99", pick(planned, "confidence > 0.99"), MUTED),
    ]
    for alpha in (0.05, 0.10):
        at = f"{alpha:.0%} limit"
        rows += [
            (f"Vouch as planned, {at}", pick(planned, "Vouch", alpha), ORANGE),
            (f"Vouch revised, {at}", pick(revised, "Vouch", alpha), BLUE),
            (f"Confidence revised, {at}", pick(revised, "certified confidence", alpha), MUTED),
        ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.52 * len(rows) + 1), sharey=True)
    for y, (_, seeds, colour) in enumerate(rows):
        for s, r in enumerate(seeds):
            shift_y = y + (s - 1) * 0.22
            interval(axes[0], shift_y, r["coverage"], r["coverage_ci"], colour)
            if r["posted"]:
                interval(axes[1], shift_y, r["risk"], r["risk_ci"], colour)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    axes[0].invert_yaxis()
    axes[0].set_title("Posted without review")
    axes[1].set_title("Wrong among posted (absent if none posted)")
    limit(axes[1], 0.05)
    limit(axes[1], 0.10)
    for ax in axes:
        percent(ax.xaxis)
        ax.set_xlim(0)
        ax.grid(axis="x", color=RULE, lw=0.6)
    size = planned["sizes"]["test"]
    fig.supxlabel(f"{size} receipts, three training seeds, 95% intervals", fontsize=10)
    fig.tight_layout()
    save(fig, "confirmation.png")


def guarantee() -> None:
    report = load("guarantee.json")
    worlds = list(dict.fromkeys(r["world"] for r in report["rows"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, alpha in zip(axes, (0.05, 0.10), strict=True):
        for rule, colour, shift_y in (("data", ORANGE, -0.13), ("fixed", BLUE, 0.13)):
            rows = [r for r in report["rows"] if r["alpha"] == alpha and r["thresholds"] == rule]
            for i, r in enumerate(rows):
                interval(ax, i + shift_y, r["violations"], r["violations_ci"], colour)
        limit(ax, report["delta"])
        ax.set_xlim(0, 0.12)
        percent(ax.xaxis)
        ax.set_title(f"Error limit {alpha:.0%}")
        ax.set_xlabel("False certificates")
    axes[0].plot([], [], "o-", color=ORANGE, label="Thresholds from the calibration scores")
    axes[0].plot([], [], "o-", color=BLUE, label="Thresholds fixed beforehand (deployed)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center")
    names = [
        w.replace("stumps", "Vouch score").replace("min_field_prob", "confidence") for w in worlds
    ]
    axes[0].set_yticks(range(len(worlds)), names, color=INK)
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "guarantee.png")


def shift() -> None:
    rows = [r for r in load("shift.json")["rows"] if r["alpha"] == 0.10]
    rows = rows[:1] + sorted(rows[1:], key=lambda r: r["shipped"]["risk"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for i, r in enumerate(rows):
        shipped = r["shipped"]
        interval(axes[0], i, r["accuracy"], r["accuracy_ci"])
        interval(axes[1], i, shipped["coverage"], shipped["coverage_ci"])
        if shipped["posted"]:
            interval(axes[2], i, shipped["risk"], shipped["risk_ci"])
    limit(axes[2], 0.10)
    for ax, title in zip(
        axes, ("Read correctly", "Posted without review", "Wrong among posted"), strict=True
    ):
        ax.set_title(title)
        ax.set_xlim(0)
        ax.grid(axis="x", color=RULE, lw=0.6)
        percent(ax.xaxis)
    axes[0].set_yticks(range(len(rows)), [condition(r["condition"]) for r in rows], color=INK)
    axes[0].invert_yaxis()
    save(fig, "shift.png")


def condition(name: str) -> str:
    return CONDITIONS.get(name, name.replace("_", " "))


def drift() -> None:
    """Share of streams alarmed within 100 receipts, by window size and share of bad photos."""
    report = load("drift.json")["windows"]
    names = [r["condition"] for r in report[1]["shifts"] if r["share_degraded"] == 1.0]
    full = {r["condition"]: r for r in report[1]["shifts"] if r["share_degraded"] == 1.0}
    names.sort(key=lambda n: -full[n]["detected_within_100"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.8), sharey=True)
    for ax, result in zip(axes, report, strict=True):
        cells = {(r["condition"], r["share_degraded"]): r for r in result["shifts"]}
        grid = np.array(
            [[cells[n, s]["detected_within_100"] for s in (0.25, 0.5, 1.0)] for n in names]
        )
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(grid):
            colour = "white" if v > 0.6 else INK
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", color=colour, fontsize=9)
        ax.set_xticks(range(3), ["25%", "50%", "100%"])
        ax.set_title(f"Window of {result['window']}")
        ax.set_xlabel("Share of photos degraded")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(names)), [condition(n) for n in names], color=INK)
    fig.suptitle("Alarm raised within 100 receipts of the change", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    save(fig, "drift.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (
        extractors,
        risk_coverage,
        targets,
        confirmation,
        guarantee,
        shift,
        drift,
    ):
        draw()
