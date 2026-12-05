"""Figures of the presentation, drawn from outputs/importance-network/results.jsonl.

Run: uv run python docs/importance-network/presentation/make_figures.py
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from bif.paths import OUTPUTS_DIR

OUT = Path(__file__).parent / "figures"
RESULTS = OUTPUTS_DIR / "importance-network" / "results.jsonl"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILY = {"mlp": ("MLP (widzi cały obraz)", BLUE, "o"), "cnn": ("konwolucyjna", ORANGE, "s")}
FAMILY["global"] = ("global (bez sieci)", AQUA, "D")
REFERENCE = "mlp-paper"
TOLERANCE_FLOOR = 0.01

plt.rcParams.update(
    {
        "font.size": 15,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)


def family(name: str) -> str:
    return name.split("-")[0]


def load() -> dict[str, list[dict[str, Any]]]:
    """Stage-2 (test set) records per candidate; every candidate has one learning rate there."""
    by: dict[str, list[dict[str, Any]]] = {}
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if r["stage"] == "test":
            by.setdefault(r["candidate"], []).append(r)
    return by


def values(recs: list[dict[str, Any]], k: int, field: str = "value") -> np.ndarray:
    return np.array([r[field] for r in sorted(recs, key=lambda r: r["seed"]) if r["k"] == k])


def tolerance(ref: np.ndarray) -> float:
    return max(2 * float(ref.std(ddof=1)), TOLERANCE_FLOOR)


def legend(ax: Axes, extra: list[Any] | None = None) -> None:
    """Family legend above the axes, where it cannot cover a mark."""
    handles = [
        plt.Line2D([], [], marker=m, color=c, linestyle="", markersize=9, label=label)
        for label, c, m in FAMILY.values()
    ]
    ax.legend(
        handles=handles + (extra or []),
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=4,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.2,
    )


def offsets(table: dict[str, tuple[int, int]], name: str) -> tuple[int, int]:
    return table.get(name, (7, -4))


def accuracy_dots(by: dict[str, list[dict[str, Any]]], k: int) -> None:
    """Mean accuracy per candidate at one k, with the reference's tolerance threshold."""
    names = sorted(by, key=lambda n: float(values(by[n], k).mean()))
    ref = values(by[REFERENCE], k)
    limit = float(ref.mean()) - tolerance(ref)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvspan(limit, 1.0, color=GRID, alpha=0.6, zorder=0)
    ax.axvline(limit, color=INK, linestyle="--", linewidth=1.4)
    for i, n in enumerate(names):
        v = values(by[n], k)
        _, color, marker = FAMILY[family(n)]
        ax.errorbar(
            v.mean(), i, xerr=v.std(ddof=1), color=MUTED, capsize=3, linewidth=1.2, zorder=2
        )
        ax.scatter(v.mean(), i, s=110, color=color, marker=marker, edgecolor="white", linewidth=1.5,
                   zorder=3)  # fmt: skip
        ax.text(1.008, i, f"{v.mean():.3f}", va="center", color=INK, fontsize=11)
    ax.text(limit - 0.006, -1.0, f"kryterium spełnione od {limit:.3f}  \u2192", va="center", ha="right",
            color=INK, fontsize=11)  # fmt: skip
    ax.set_ylim(-1.6, len(names) - 0.5)
    ax.set_yticks(range(len(names)), [f"{n} (referencja)" if n == REFERENCE else n for n in names])
    ax.set_xlim(0.42, 1.0)
    ax.set_xlabel(f"accuracy post hoc dla k = {k} (średnia z 5 seedów, wąsy: odch. std.)")
    ax.grid(axis="y", visible=False)
    legend(ax)
    fig.savefig(OUT / f"accuracy_k{k}.pdf")
    plt.close(fig)


COST_OFFSETS: dict[str, dict[str, tuple[int, int]]] = {
    "params": {
        "global": (-14, -17),
        "cnn-local-half": (10, -5),
        "cnn-local": (8, 2),
        "mlp-30": (8, -13),
        "mlp-100": (-20, 9),
        "mlp-300": (8, -4),
        "mlp-paper": (-66, -4),
    },
    "mult_adds": {
        "mlp-3": (-40, -4),
        "cnn-local": (8, 3),
        "cnn-local-half": (-30, -19),
        "mlp-10": (8, -2),
        "mlp-30": (-44, -4),
        "mlp-100": (-52, 6),
        "cnn-wide": (-6, 9),
        "mlp-300": (8, -11),
        "cnn-neigh": (8, -11),
        "cnn-wide-half": (-88, -4),
        "mlp-paper": (-66, -4),
    },
}
LEAK_OFFSETS: dict[str, tuple[int, int]] = {
    "mlp-100": (-24, 9),
    "mlp-300": (8, 2),
    "mlp-30": (8, -11),
    "mlp-paper": (-70, -4),
}


def cost_scatter(by: dict[str, list[dict[str, Any]]], k: int) -> None:
    """Accuracy against both cost measures (small multiples, shared y axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, field, label in zip(
        axes,
        ("params", "mult_adds"),
        ("liczba parametrów", "mnożenia-dodawania na wyjaśnienie"),
        strict=True,
    ):
        for n, recs in by.items():
            _, color, marker = FAMILY[family(n)]
            x = max(recs[0][field], 30)  # global has 0 multiply-adds: drawn at the left edge
            y = float(values(recs, k).mean())
            ax.scatter(x, y, s=90, color=color, marker=marker, edgecolor="white", linewidth=1.5)
            ax.annotate(n, (x, y), xytext=offsets(COST_OFFSETS[field], n),
                        textcoords="offset points", fontsize=9.5)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlabel(label + " (skala log.)")
        ax.set_xlim(20, 2e6)
    axes[0].set_ylabel(f"accuracy post hoc, k = {k}")
    legend(axes[0])
    fig.savefig(OUT / f"cost_k{k}.pdf")
    plt.close(fig)


def leak_scatter(by: dict[str, list[dict[str, Any]]], k: int) -> None:
    """Label leak against accuracy: the best network is the one that leaks the class most."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for n, recs in by.items():
        _, color, marker = FAMILY[family(n)]
        x = float(values(recs, k, "leak").mean())
        y = float(values(recs, k).mean())
        ax.scatter(x, y, s=100, color=color, marker=marker, edgecolor="white", linewidth=1.5)
        ax.annotate(n, (x, y), xytext=offsets(LEAK_OFFSETS, n), textcoords="offset points",
                    fontsize=10)  # fmt: skip
    ax.set_xlim(-0.4, 2 * k + 0.3)
    ax.axvline(2 * k, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(2 * k - 0.1, 0.70, "maksimum: klasy wybierają\nrozłączne łatki", color=MUTED,
            fontsize=10, ha="right")  # fmt: skip
    ax.set_xlabel(f"wyciek etykiety dla k = {k} (0 = obie klasy wybierają te same łatki)")
    ax.set_ylabel(f"accuracy post hoc, k = {k}")
    legend(ax)
    fig.savefig(OUT / f"leak_k{k}.pdf")
    plt.close(fig)


def seed_strip(by: dict[str, list[dict[str, Any]]], k: int) -> None:
    """Every seed as a dot: spread between seeds and the runs that diverged to NaN."""
    names = sorted(by, key=lambda n: by[n][0]["mult_adds"])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, n in enumerate(names):
        recs = sorted((r for r in by[n] if r["k"] == k), key=lambda r: r["seed"])
        acc = np.array([r["value"] for r in recs])
        dead = np.array([bool(np.isnan(r["epoch_losses"]).any()) for r in recs])
        _, color, marker = FAMILY[family(n)]
        ax.scatter(acc[~dead], np.full((~dead).sum(), i), s=70, color=color, marker=marker,
                   edgecolor="white", linewidth=1.2, zorder=3)  # fmt: skip
        if dead.any():
            ax.scatter(0.509, i, s=90, color=INK, marker="x", linewidth=2, zorder=4)
            ax.text(0.522, i, f"{dead.sum()} z 5 seedów: strata = NaN", va="center", fontsize=10.5)
    ax.axvline(0.509, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(0.512, -0.3, "poziom losowy", color=MUTED, fontsize=10, va="center")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(f"accuracy post hoc dla k = {k}; jeden punkt = jeden seed")
    ax.set_xlim(0.48, 1.0)
    ax.grid(axis="y", visible=False)
    legend(ax)
    fig.savefig(OUT / f"seeds_k{k}.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    by = load()
    accuracy_dots(by, 3)
    cost_scatter(by, 5)
    leak_scatter(by, 5)
    seed_strip(by, 5)


if __name__ == "__main__":
    main()
