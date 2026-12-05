# ruff: noqa: RUF001  # the Polish report text uses typographic characters on purpose
"""Markdown report of the MNIST importance-network experiment (decisions 6, 7 and 9).

Generated from outputs/importance-network/results.jsonl and deterministic for a given set of
records: no timestamps, no dependence on record order. Criterion and winner come from
bif.importance_network.analysis; this module only lays them out.
"""

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # to plot without Xserver
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from bif.importance_network.analysis import (
    KS,
    REFERENCE,
    TEST_SEEDS,
    Record,
    choose_lr,
    meets_criterion,
    paper_row,
    reference,
    statuses,
    test_mean_std,
    winner,
)
from bif.importance_network.specs import PAPER_LR
from bif.mnist.importance_networks import CANDIDATES, Cost, cost
from bif.paths import ROOT
from bif.reproduce.criterion import tolerance

REPORT_FILE = ROOT / "docs" / "importance-network" / "mnist-architecture.md"
DASH = "–"


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _int(n: int) -> str:
    """Thousands separated by spaces, as in the design's cost table."""
    return f"{n:,}".replace(",", " ")


def _by_cost() -> list[str]:
    """Candidates by multiply-adds, then parameters, then the design table order."""
    return sorted(
        CANDIDATES, key=lambda c: (cost(c).mult_adds, cost(c).params, CANDIDATES.index(c))
    )


def _runs(records: Sequence[Record], candidate: str, stage: str, lr: float) -> list[Record]:
    """Records of one (candidate, stage, lr), in a fixed order; a later duplicate replaces one."""
    out: dict[tuple[int, int], Record] = {}
    for r in records:
        if r["candidate"] == candidate and r["stage"] == stage and float(r["lr"]) == lr:
            out[(int(r["seed"]), int(r["k"]))] = r
    return [out[key] for key in sorted(out)]


def _leak(runs: list[Record]) -> str:
    """Mean leak per k over seeds; a dash for a k whose records carry none."""
    parts = []
    for k in KS:
        values = [float(r["leak"]) for r in runs if r["k"] == k and r.get("leak") is not None]
        parts.append(f"{sum(values) / len(values):.2f}" if values else DASH)
    return DASH if all(p == DASH for p in parts) else " / ".join(parts)


def _train_time(runs: list[Record]) -> str:
    """Mean training time of the importance network over seeds (one value per run)."""
    per_seed = {int(r["seed"]): float(r["train_seconds"]) for r in runs if "train_seconds" in r}
    if not per_seed:
        return DASH
    return f"{sum(per_seed.values()) / len(per_seed):.1f} s"


def _status(records: Sequence[Record], candidate: str) -> str:
    """Per-k statuses; one word when they all agree (e.g. BRAK for a candidate without results)."""
    values = list(statuses(records, candidate).values())
    if len(set(values)) == 1:
        return f"**{values[0]}**"
    return " / ".join(values)


def _criterion(records: Sequence[Record], candidate: str) -> str:
    if candidate == REFERENCE:
        return "referencja"
    return "tak" if meets_criterion(records, candidate) else "nie"


def _candidate_row(records: Sequence[Record], candidate: str) -> str:
    c = cost(candidate)
    lr = choose_lr(records, candidate)
    accs = []
    for k in KS:
        ms = test_mean_std(records, candidate, k)
        accs.append(DASH if ms is None else f"{_fmt(ms[0])} ± {_fmt(ms[1])}")
    runs = [] if lr is None else _runs(records, candidate, "test", lr)
    cells = [
        f"`{candidate}`",
        _int(c.params),
        _int(c.mult_adds),
        DASH if lr is None else f"{lr:g}",
        *accs,
        _status(records, candidate),
        _criterion(records, candidate),
        _leak(runs),
        _train_time(runs),
    ]
    return "| " + " | ".join(cells) + " |"


def _k_head() -> str:
    return " | ".join(f"k = {k}" for k in KS)


def _candidate_table(records: Sequence[Record]) -> list[str]:
    head = (
        f"| Kandydat | Parametry | Mnożenia-dodawania | lr | {_k_head()} "
        "| Status (k = 1..5) | Kryterium | Wyciek (k = 1..5) | Czas uczenia |"
    )
    sep = "|---" * (head.count("|") - 1) + "|"  # one cell per header column
    return [head, sep, *(_candidate_row(records, c) for c in _by_cost())]


def _paper_and_reference(records: Sequence[Record]) -> list[str]:
    """The untuned paper row and the tuned reference with the tolerance of every k."""
    paper_runs = _runs(records, REFERENCE, "paper", PAPER_LR)
    n_seeds = len({int(r["seed"]) for r in paper_runs})
    paper_cells = []
    ref_cells = []
    tol_cells = []
    for k in KS:
        pr = paper_row(records, k)
        paper_cells.append(DASH if pr is None else f"{_fmt(pr[0])} ± {_fmt(pr[1])}")
        ref = reference(records, k)
        ref_cells.append(DASH if ref is None else f"{_fmt(ref.value)} ± {_fmt(ref.sigma or 0.0)}")
        tol_cells.append(DASH if ref is None else _fmt(tolerance(ref.sigma, "mnist")))
    ref_lr = choose_lr(records, REFERENCE)
    ref_runs = [] if ref_lr is None else _runs(records, REFERENCE, "test", ref_lr)
    ref_seeds = len({int(r["seed"]) for r in ref_runs})
    lr_text = DASH if ref_lr is None else f"{ref_lr:g}"
    return [
        f"| Wiersz | lr | n | {_k_head()} | Wyciek (k = 1..5) | Czas uczenia |",
        "|---" * (5 + len(KS)) + "|",
        f"| Wiersz papera (`{REFERENCE}`, bez strojenia) | {PAPER_LR:g} | {n_seeds} "
        f"| {' | '.join(paper_cells)} | {_leak(paper_runs)} | {_train_time(paper_runs)} |",
        f"| Referencja (strojony `{REFERENCE}`) | {lr_text} | {ref_seeds}/{len(TEST_SEEDS)} "
        f"| {' | '.join(ref_cells)} | {_leak(ref_runs)} | {_train_time(ref_runs)} |",
        f"| Tolerancja = max(2·σ referencji, 0.01) | | | {' | '.join(tol_cells)} | | |",
    ]


def _winner(records: Sequence[Record]) -> list[str]:
    name = winner(records, CANDIDATES)
    if name is None:
        missing = any(reference(records, k) is None for k in KS)
        why = " (brak kompletnej referencji)" if missing else ""
        return [
            f"Zwycięzcy nie ma: żaden kandydat poza referencją nie spełnia kryterium jakości{why}. "
            f"Zmiana o rozmiarze łatki użyje `{REFERENCE}`."
        ]
    c = cost(name)
    return [
        f"Zwycięzca: **`{name}`** ({_int(c.mult_adds)} mnożeń-dodawań, "
        f"{_int(c.params)} parametrów)."
    ]


def _plotted(records: Sequence[Record]) -> list[tuple[str, Cost, list[float]]]:
    """Candidates with complete stage-2 results: name, cost and mean accuracy per k."""
    out = []
    for c in _by_cost():
        ms = [test_mean_std(records, c, k) for k in KS]
        if all(m is not None for m in ms):
            out.append((c, cost(c), [m[0] for m in ms if m is not None]))
    return out


def render(records: list[Record], figure: str | None = None) -> str:
    """Report text; `figure` is the figure's path relative to the report (None: no figure)."""
    commits = sorted({str(r["git_commit"]) for r in records if "git_commit" in r}) or [DASH]
    envs = sorted({str(r["env"]) for r in records if "env" in r}) or [DASH]
    threads = sorted({int(r["threads"]) for r in records if "threads" in r})
    if figure is not None:
        figure_lines = [f"![Accuracy względem kosztu]({figure})"]
    elif not _plotted(records):
        figure_lines = ["Wykres: brak kandydata z kompletem wyników etapu 2."]
    else:
        figure_lines = []
    out = [
        "# Architektura sieci ważności MNIST 3 vs 8",
        "",
        "Plik generowany przez `uv run bif-importance-network --report` z "
        "`outputs/importance-network/results.jsonl`; nie edytować ręcznie.",
        "",
        f"- Commit(y): {', '.join(f'`{c}`' for c in commits)}",
        f"- Środowisko: {', '.join(f'`{e}`' for e in envs)}",
        f"- Wątki torch na przebieg: {', '.join(map(str, threads)) or DASH}",
        "",
        "Learning rate każdego kandydata wybrany z siatki 0.001, 0.003, 0.01 na podziale "
        "walidacyjnym (20% części treningowej), seedy 0 i 1, po średnim accuracy post hoc po "
        "seedach i k = 1..5; przy remisie mniejszy. Accuracy ± std (ddof=1) pochodzi z przebiegów "
        "z wybranym learning rate na pełnej części treningowej i zbiorze testowym, seedy 0..4.",
        "",
        "Status liczony istniejącym kryterium reprodukcji ze strojonym `mlp-paper` w miejscu "
        "wartości papera: tolerancja = max(2·σ referencji, 0.01); **ZGODNE**: |średnia − "
        "referencja| ≤ tolerancja; **LEPSZE**: powyżej; **ROZNICA**: poniżej; **BRAK**: brak "
        "kompletu wyników kandydata albo referencji. Kryterium spełnia kandydat ze statusem "
        "ZGODNE albo LEPSZE dla każdego k. Wyciek: suma po łatkach różnicy częstości wyboru łatki "
        "między klasami na zbiorze testowym, średnia po seedach (0: te same łatki w obu klasach, "
        "2k: zupełnie różne); nie wpływa na status ani wybór zwycięzcy. Mnożenia-dodawania na "
        "jedno wyjaśnienie, liczone analitycznie z kształtów warstw. Czas uczenia sieci ważności "
        "to miara pomocnicza zależna od maszyny.",
        "",
        "## Kandydaci (posortowani po mnożeniach-dodawaniach)",
        "",
        *_candidate_table(records),
        "",
        "## Wiersz papera i referencja",
        "",
        "Wiersz papera to `mlp-paper` z learning rate 0.003 ścieżką `bif-mnist` (powiązanie z "
        "Tab. 4); nie jest kandydatem. Referencja kryterium to strojony `mlp-paper` z etapu 2.",
        "",
        *_paper_and_reference(records),
        "",
        "## Zwycięzca",
        "",
        "Spośród kandydatów spełniających kryterium (bez referencji) wygrywa ten z najmniejszą "
        "liczbą mnożeń-dodawań; przy remisie mniejsza liczba parametrów.",
        "",
        *_winner(records),
        "",
        "## Accuracy względem kosztu",
        "",
        *figure_lines,
        "",
    ]
    return "\n".join(out)


# one sequential hue for the ordinal k (light -> dark), steps of matplotlib's Blues ramp
_K_COLORS = ("#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594")


def _log_positions(ax: Axes, costs: list[int]) -> list[float]:
    """Set a log x axis and return where each cost is drawn.

    "global" has 0 multiply-adds, which a log axis cannot show: zeros are drawn one decade below
    the smallest positive cost, at a tick labelled 0 and set off by a dashed line.
    """
    ax.set_xscale("log")
    positive = [c for c in costs if c > 0]
    low = math.floor(math.log10(min(positive))) if positive else 1
    high = max(math.ceil(math.log10(max(positive))) if positive else low, low + 1)
    if all(c > 0 for c in costs):
        return [float(c) for c in costs]
    zero_at = 10.0 ** (low - 1)
    ax.minorticks_off()
    ax.set_xticks(
        [zero_at, *(10.0**n for n in range(low, high + 1))],
        ["0", *(f"$10^{{{n}}}$" for n in range(low, high + 1))],
    )
    ax.axvline(zero_at * 10**0.5, color="#bbbbbb", linestyle="--", linewidth=0.8)
    return [float(c) if c > 0 else zero_at for c in costs]


def _plot(points: list[tuple[str, Cost, list[float]]], path: Path) -> None:
    """Accuracy against parameters and against multiply-adds, one panel each (never two axes)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    measures = (
        ("Parametry", [c.params for _, c, _ in points]),
        ("Mnożenia-dodawania", [c.mult_adds for _, c, _ in points]),
    )
    for ax, (label, costs) in zip(axes, measures, strict=True):
        xs = _log_positions(ax, costs)
        for i, k in enumerate(KS):
            ax.plot(
                xs,
                [accs[i] for _, _, accs in points],
                "o",
                color=_K_COLORS[i],
                markersize=6,
                label=f"k = {k}",
            )
        for (name, _, accs), x in zip(points, xs, strict=True):
            ax.annotate(
                name,
                (x, min(accs)),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=7,
                color="#444444",
            )
        ax.set_xlabel(f"{label} (skala log)")
        ax.grid(True, which="major", color="#dddddd", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Accuracy post hoc (zbiór testowy, średnia po seedach)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(KS), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    # no Software/date metadata, so the same results give the same bytes
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def write_report(records: list[Record], path: Path = REPORT_FILE) -> None:
    """Write the markdown and, when a candidate has complete results, the figure next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    points = _plotted(records)
    figure: Path | None = None
    if points:
        figure = path.with_suffix(".png")
        _plot(points, figure)
    path.write_text(render(records, None if figure is None else figure.name))
