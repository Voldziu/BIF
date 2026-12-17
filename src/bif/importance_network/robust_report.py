# ruff: noqa: RUF001  # the Polish report text uses typographic characters on purpose
"""Markdown report of the robust evaluation (docs/importance-network/mnist-robust-eval.md).

Generated from the architecture experiment's records (learning rates, post-hoc accuracy for
comparison) together with outputs/importance-network/robust.jsonl. Deterministic for a given
set of records: no timestamps, no dependence on record order. Criteria and the robust winner
come from bif.importance_network.analysis; this module only lays them out.
"""

import math
from collections.abc import Sequence
from pathlib import Path

from bif.importance_network.analysis import (
    KS,
    REFERENCE,
    Record,
    meets_criterion,
    reference,
    statuses,
    test_mean_std,
    winner,
)
from bif.importance_network.robust import LABEL_CODER, RANDOM, RANDOM_INK, STAGE
from bif.mnist.importance_networks import CANDIDATES, cost
from bif.paths import ROOT
from bif.reproduce.criterion import tolerance
from bif.reproduce.runner import mean_std

REPORT_FILE = ROOT / "docs" / "importance-network" / "mnist-robust-eval.md"
DASH = "–"
SUFFICIENCY = "sufficiency"
CONF_DROP = "conf_drop"
ROBUST_FIELDS = (SUFFICIENCY, CONF_DROP)
_FIELD_NAMES = {SUFFICIENCY: "wystarczalność treści", CONF_DROP: "spadek pewności g"}


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _by_cost() -> list[str]:
    return sorted(
        CANDIDATES, key=lambda c: (cost(c).mult_adds, cost(c).params, CANDIDATES.index(c))
    )


def _robust(records: Sequence[Record]) -> list[Record]:
    return [r for r in records if r["stage"] == STAGE]


def _per_seed(records: Sequence[Record], name: str, field: str, k: int) -> list[float]:
    """Values of one row and k, one per seed (a later record of the same seed replaces one)."""
    out: dict[int, float] = {}
    for r in _robust(records):
        if r["candidate"] == name and int(r["k"]) == k and r.get(field) is not None:
            out[int(r["seed"])] = float(r[field])
    return [out[s] for s in sorted(out)]


def _row_mean_std(
    records: Sequence[Record], name: str, field: str, k: int
) -> tuple[float, float] | None:
    """Candidates: mean and std over all test seeds at the chosen lr; reserved rows: any seeds."""
    if name in CANDIDATES:
        return test_mean_std(records, name, k, field=field, stage=STAGE)
    values = _per_seed(records, name, field, k)
    return mean_std(values) if values else None


def _ms(ms: tuple[float, float] | None) -> str:
    return DASH if ms is None else f"{_fmt(ms[0])} ± {_fmt(ms[1])}"


def _nan_runs(records: Sequence[Record]) -> list[tuple[str, int]]:
    """(candidate, seed) of runs with a NaN in a measure or in the training loss of stage 2."""
    out: set[tuple[str, int]] = set()
    for r in records:
        if r["stage"] not in (STAGE, "test"):
            continue
        for v in r.values():
            values = v if isinstance(v, list) else [v]  # e.g. the per-epoch losses of stage 2
            if any(isinstance(x, float) and math.isnan(x) for x in values):
                out.add((str(r["candidate"]), int(r["seed"])))
    return sorted(out)


def _name(name: str, nan: set[str]) -> str:
    return f"`{name}`" + (" †" if name in nan else "")


def _k_head() -> str:
    return " | ".join(f"k = {k}" for k in KS)


def _sep(head: str) -> str:
    return "|---" * (head.count("|") - 1) + "|"


def _status(records: Sequence[Record], name: str, field: str, stage: str) -> str:
    values = list(statuses(records, name, field=field, stage=stage).values())
    if len(set(values)) == 1:
        return f"**{values[0]}**"
    return " / ".join(values)


def _criterion(records: Sequence[Record], name: str, field: str, stage: str) -> str:
    if name == REFERENCE:
        return "referencja"
    return "tak" if meets_criterion(records, name, field=field, stage=stage) else "nie"


def _measure_table(
    records: Sequence[Record], field: str, baselines: Sequence[str], nan: set[str]
) -> list[str]:
    head = f"| Wiersz | Mnożenia-dodawania | {_k_head()} | Status (k = 1..5) | Kryterium |"
    rows = [head, _sep(head)]
    for b in baselines:
        cells = [_ms(_row_mean_std(records, b, field, k)) for k in KS]
        rows.append(f"| poziom odniesienia `{b}` | {DASH} | {' | '.join(cells)} | | |")
    for c in _by_cost():
        cells = [_ms(_row_mean_std(records, c, field, k)) for k in KS]
        rows.append(
            f"| {_name(c, nan)} | {_int(cost(c).mult_adds)} | {' | '.join(cells)} "
            f"| {_status(records, c, field, STAGE)} | {_criterion(records, c, field, STAGE)} |"
        )
    tol = []
    for k in KS:
        ref = reference(records, k, field=field, stage=STAGE)
        tol.append(DASH if ref is None else _fmt(tolerance(ref.sigma, "mnist")))
    rows.append(f"| Tolerancja = max(2·σ `{REFERENCE}`, 0.01) | | {' | '.join(tol)} | | |")
    return rows


def _flip_table(records: Sequence[Record], nan: set[str]) -> list[str]:
    head = f"| Wiersz | {_k_head()} |"
    rows = [head, _sep(head)]
    for name in (RANDOM, RANDOM_INK, *_by_cost()):
        cells = [_ms(_row_mean_std(records, name, "flip", k)) for k in KS]
        label = f"poziom odniesienia `{name}`" if name in (RANDOM, RANDOM_INK) else _name(name, nan)
        rows.append(f"| {label} | {' | '.join(cells)} |")
    return rows


def _posthoc_table(records: Sequence[Record], nan: set[str]) -> list[str]:
    """Post-hoc accuracy of the architecture experiment and its criterion, for comparison."""
    head = f"| Wiersz | {_k_head()} | Kryterium (accuracy post hoc) |"
    rows = [head, _sep(head)]
    cells = [_ms(_row_mean_std(records, RANDOM, "posthoc", k)) for k in KS]
    rows.append(f"| poziom odniesienia `{RANDOM}` | {' | '.join(cells)} | |")
    for c in _by_cost():
        cells = [_ms(test_mean_std(records, c, k)) for k in KS]
        rows.append(
            f"| {_name(c, nan)} | {' | '.join(cells)} | {_criterion(records, c, 'value', 'test')} |"
        )
    return rows


def _summary_table(records: Sequence[Record]) -> list[str]:
    head = "| Kandydat | Wystarczalność treści | Spadek pewności g | Oba |"
    rows = [head, _sep(head)]
    for c in _by_cost():
        if c == REFERENCE:
            rows.append(f"| `{c}` | referencja | referencja | referencja |")
            continue
        a, b = (meets_criterion(records, c, field=f, stage=STAGE) for f in ROBUST_FIELDS)
        rows.append(
            f"| `{c}` | {'tak' if a else 'nie'} | {'tak' if b else 'nie'} "
            f"| {'tak' if a and b else 'nie'} |"
        )
    return rows


def _winner(records: Sequence[Record]) -> list[str]:
    name = winner(records, CANDIDATES, fields=ROBUST_FIELDS, stage=STAGE)
    if name is None:
        missing = any(
            reference(records, k, field=f, stage=STAGE) is None for f in ROBUST_FIELDS for k in KS
        )
        why = " (brak kompletnej referencji)" if missing else ""
        return [
            "Zwycięzcy odpornego nie ma: żaden kandydat poza referencją nie spełnia obu "
            f"kryteriów odpornych{why}."
        ]
    c = cost(name)
    return [
        f"Zwycięzca odporny: **`{name}`** ({_int(c.mult_adds)} mnożeń-dodawań, "
        f"{_int(c.params)} parametrów)."
    ]


def _means(records: Sequence[Record], name: str, field: str) -> str:
    """Mean over seeds per k as "a / b / c / d / e"; a dash for a k without values."""
    parts = []
    for k in KS:
        ms = _row_mean_std(records, name, field, k)
        parts.append(DASH if ms is None else _fmt(ms[0]))
    return DASH if all(p == DASH for p in parts) else " / ".join(parts)


def _diagnostics_table(records: Sequence[Record], nan: set[str]) -> list[str]:
    head = (
        "| Wiersz | Klasa z samych łatek | Accuracy post hoc | Wystarczalność treści "
        "| Wystarczalność po zamianie z przeciwną klasą |"
    )
    rows = [head, _sep(head)]
    rows.append(
        f"| koder etykiety `{LABEL_CODER}` | {_means(records, LABEL_CODER, 'probe')} "
        f"| {_means(records, LABEL_CODER, 'posthoc')} "
        f"| {_means(records, LABEL_CODER, SUFFICIENCY)} | {DASH} |"
    )
    rows.append(
        f"| poziom odniesienia `{RANDOM}` | {DASH} | {_means(records, RANDOM, 'posthoc')} "
        f"| {_means(records, RANDOM, SUFFICIENCY)} | {DASH} |"
    )
    for c in _by_cost():
        rows.append(
            f"| {_name(c, nan)} | {_means(records, c, 'probe')} | {_means(records, c, 'posthoc')} "
            f"| {_means(records, c, SUFFICIENCY)} | {_means(records, c, 'swap_sufficiency')} |"
        )
    return rows


def _stability(records: Sequence[Record]) -> list[str]:
    """Largest difference of mean content sufficiency between the evaluators of seed 0 and 1."""
    best: tuple[float, str, int] | None = None
    for name in (RANDOM, LABEL_CODER, *_by_cost()):
        for k in KS:
            a = _row_mean_std(records, name, SUFFICIENCY, k)
            b = _row_mean_std(records, name, "sufficiency_alt", k)
            if a is None or b is None or math.isnan(a[0]) or math.isnan(b[0]):
                continue
            d = abs(a[0] - b[0])
            if best is None or d > best[0]:
                best = (d, name, k)
    if best is None:
        return ["Brak wyników obu klasyfikatorów oceniających."]
    return [
        "Największa różnica średniej wystarczalności treści między klasyfikatorami oceniającymi "
        f"z seedem 0 i 1: **{_fmt(best[0])}** (`{best[1]}`, k = {best[2]})."
    ]


def _nan_lines(runs: list[tuple[str, int]]) -> list[str]:
    if not runs:
        return ["Żaden przebieg nie dał NaN."]
    listed = ", ".join(f"`{c}` seed {s}" for c, s in runs)
    return [
        f"† Przebiegi z NaN w stracie uczenia albo w wynikach: {listed}. Wybór łatek takiej "
        "sieci jest bezwartościowy; jej wyniki wchodzą do średnich po seedach, tak jak w "
        "raporcie architektury, i zaniżają je."
    ]


def render(records: list[Record]) -> str:
    robust = _robust(records)
    commits = sorted({str(r["git_commit"]) for r in robust if "git_commit" in r}) or [DASH]
    envs = sorted({str(r["env"]) for r in robust if "env" in r}) or [DASH]
    threads = sorted({int(r["threads"]) for r in robust if "threads" in r})
    epochs = sorted({int(r["evaluator_epochs"]) for r in robust if "evaluator_epochs" in r})
    nan_runs = _nan_runs(records)
    nan = {c for c, _ in nan_runs}
    out = [
        "# Odporna ocena sieci ważności MNIST 3 vs 8",
        "",
        "Plik generowany przez `uv run bif-importance-network --robust --report` z "
        "`outputs/importance-network/results.jsonl` i `outputs/importance-network/robust.jsonl`; "
        "nie edytować ręcznie.",
        "",
        f"- Commit(y): {', '.join(f'`{c}`' for c in commits)}",
        f"- Środowisko: {', '.join(f'`{e}`' for e in envs)}",
        f"- Wątki torch na przebieg: {', '.join(map(str, threads)) or DASH}",
        f"- Epoki klasyfikatora oceniającego: {', '.join(map(str, epochs)) or DASH}",
        "",
        "Te same sieci ważności co w etapie 2 eksperymentu architektury: ten sam model g, seed "
        "i learning rate, zbiór testowy, seedy 0..4; wartość ± std (ddof=1) po seedach.",
        "",
        "- **Wystarczalność treści**: accuracy klasyfikatora oceniającego względem prawdziwej "
        "etykiety na obrazach testowych z zachowanymi k łatkami o najwyższej ważności. "
        "Klasyfikator oceniający dostaje piksele i maskę łatek; był uczony na części treningowej "
        "z maskami losowanymi niezależnie od obrazu (1..5 łatek), więc nie może odczytać klasy "
        "z samego położenia łatek. Wyniki liczy klasyfikator z seedem 0.",
        "- **Wierność względem g**: po wyzerowaniu k wskazanych łatek mierzona jest zmiana "
        "odpowiedzi g względem jego odpowiedzi na pełnym obrazie (nie prawdziwej etykiety): "
        "spadek pewności to średni spadek prawdopodobieństwa klasy przewidzianej przez g, "
        "zmiana klasy to odsetek obrazów, w których g zmienia klasę.",
        "- Poziomy odniesienia: `random` to k łatek losowanych jednostajnie, `random-ink` to k "
        "łatek losowanych spośród łatek z tuszem (ostrzejszy dla wierności, bo usunięcie tła "
        "niczego nie zmienia).",
        "",
        "Kryterium odporne: dla każdego k średnia kandydata nie niższa od średniej `mlp-paper` o "
        "więcej niż max(2·σ `mlp-paper`, 0.01), osobno dla wystarczalności treści i spadku "
        "pewności g (dla spadku pewności 0.01 to jednostki prawdopodobieństwa). Statusy jak w "
        "raporcie architektury: **ZGODNE**, **LEPSZE** (powyżej tolerancji), **ROZNICA** (poniżej), "
        "**BRAK** (brak kompletu wyników).",
        "",
        "Learning rate każdego kandydata wybrano w etapie 1 starą miarą (accuracy post hoc), "
        "która nagradza wyciek; ustawienia sprzyjające wyciekowi mogą więc być faworyzowane. "
        "Usunięcie łatek daje obrazy spoza rozkładu uczenia g; g nie był douczany.",
        "",
        "## Wystarczalność treści",
        "",
        *_measure_table(records, SUFFICIENCY, (RANDOM,), nan),
        "",
        "## Wierność względem g: spadek pewności",
        "",
        *_measure_table(records, CONF_DROP, (RANDOM, RANDOM_INK), nan),
        "",
        "## Wierność względem g: zmiana klasy",
        "",
        *_flip_table(records, nan),
        "",
        "## Accuracy post hoc (eksperyment architektury, dla porównania)",
        "",
        *_posthoc_table(records, nan),
        "",
        "## Kryterium odporne i zwycięzca",
        "",
        *_summary_table(records),
        "",
        "Spośród kandydatów spełniających oba kryteria (bez referencji) wygrywa ten z najmniejszą "
        "liczbą mnożeń-dodawań; przy remisie mniejsza liczba parametrów.",
        "",
        *_winner(records),
        "",
        "## Diagnostyka miary",
        "",
        "Średnie po seedach dla k = 1..5. Klasa z samych łatek: regresja logistyczna widzi tylko, "
        "które łatki wybrano (bez pikseli), uczona na części treningowej. Koder etykiety wybiera "
        "łatki wyłącznie na podstawie prawdziwej klasy (trójki: łatki o parzystym indeksie, "
        "ósemki: o nieparzystym). Odporna miara powinna dać mu wynik bliski poziomowi "
        "losowemu, a zamiana łatek z obrazem przeciwnej klasy nie powinna spychać "
        "wystarczalności wyraźnie poniżej 0.5. Diagnostyka nie wpływa na statusy.",
        "",
        *_diagnostics_table(records, nan),
        "",
        "## Stabilność miary",
        "",
        *_stability(records),
        "",
        "## Przebiegi z NaN",
        "",
        *_nan_lines(nan_runs),
        "",
    ]
    return "\n".join(out)


def write_report(records: list[Record], path: Path = REPORT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(records))
