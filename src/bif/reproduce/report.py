# ruff: noqa: RUF001  # the Polish report text uses typographic characters on purpose
"""Markdown report comparing our BIF results with the paper (deterministic for a given JSONL)."""

from pathlib import Path
from typing import Any

from bif.checkpoints import G_CHECKPOINTS
from bif.paths import ROOT
from bif.reproduce.cells import SYN_GLOBAL, SYN_NAMES, Cell, base_hparams
from bif.reproduce.criterion import Status, load_reference, status, tolerance
from bif.reproduce.results import (
    VAL_GRID_SOURCE,
    VAL_GRIDS,
    Failures,
    Series,
    failures,
    leak_values,
    paper_ref,
    pick_winner,
    series,
    series_status,
    val_tunable,
    val_winner,
)
from bif.reproduce.store import hp_hash

REPORT_FILE = ROOT / "docs" / "reproduction" / "bif-paper-results.md"

VARIANT_LABEL = {
    "global": "global (pe, bez KL)",
    "inst-samp": "inst, samp",
    "inst-pe": "inst, pe",
    "local-params": "local, params.yml (samp + KL)",
    "local-paper-b1": "local, wg B.1 (pe, bez KL)",
    "local": "local",
}
DATASET_LABEL = {
    **{k: f"{v} ({k})" for k, v in SYN_NAMES.items()},
    "adult_short": "Adult",
    "credit": "Credit",
    "mnist": "MNIST 3 vs 8",
}


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _row(
    ref_data: dict[str, Any],
    cell: Cell,
    k: int | None,
    s: Series,
    seeds: list[int],
    hp_label: str,
    failed: Failures,
    leak: str | None = None,
) -> str:
    """One row of a table; `leak` adds the leak column of Table 1."""
    by_seed = s.get(k, {})
    values = [by_seed[x] for x in seeds if x in by_seed]
    n_failed = len(failed.get(k, set()) & set(seeds))
    ref = paper_ref(ref_data, cell, k)
    complete = len(values) == len(seeds)
    if values:
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1) if len(values) > 1 else 0.0
        ours = f"{_fmt(mean)} ± {_fmt(var**0.5)}"
    else:
        mean, ours = 0.0, "–"
    st: Status = "NIEUDANE" if n_failed else status(mean if complete else None, ref, cell.metric)
    n_col = f"{len(values)}/{len(seeds)}" + (f", {n_failed} NaN" if n_failed else "")
    sigma = "brak" if ref.sigma is None else _fmt(ref.sigma)
    k_col = "" if k is None else f" | {k}"
    line = (
        f"| {DATASET_LABEL[cell.dataset]} | {VARIANT_LABEL[cell.variant]}{k_col} | {hp_label} "
        f"| {ours} | {n_col} | {_fmt(ref.value)} ± {sigma} "
        f"| {_fmt(tolerance(ref.sigma, cell.metric))} | **{st}** |"
    )
    return line if leak is None else f"{line} {leak} |"


def _tuned_label(hp: dict[str, Any]) -> str:
    return f"po strojeniu (lr={hp['lr']}, alpha={hp['alpha']}, epochs={hp['epochs']})"


def _was_tuned(
    records: list[dict[str, Any]], cell: Cell, threads: int, source: str = "grid"
) -> bool:
    return any(
        r["cell_id"] == cell.cell_id and r["hp_source"] == source and r["threads"] == threads
        for r in records
    )


def _val_result(
    cell: Cell, records: list[dict[str, Any]], threads: int
) -> tuple[str, dict[str, Any] | None]:
    """Label of the `--tune-val` row and the winner whose runs it shows (None: no result).

    The runs are found by the winner's hp_hash, so a winner equal to another source's
    configuration shows that source's (identical) runs.
    """
    if not _was_tuned(records, cell, threads, VAL_GRID_SOURCE):
        return "na walidacji (nie uruchomiono)", None
    winner, reason = val_winner(cell, records, threads)
    if winner is None:
        why = "cała siatka nieudana" if reason == "all_failed" else "siatka niepełna"
        return f"na walidacji ({why})", None
    config = ", ".join(f"{key}={winner[key]}" for key in VAL_GRIDS[cell.variant])
    return f"na walidacji ({config})", winner


def _leak(
    records: list[dict[str, Any]],
    cell: Cell,
    hp: dict[str, Any] | None,
    threads: int,
    seeds: list[int],
) -> str:
    """Mean leak / leak_truth of the row's successful seeds; a dash when no record has them."""
    by_seed = {} if hp is None else leak_values(records, cell.cell_id, hp_hash(hp), threads, seeds)
    pairs = [p for p in by_seed.values() if p is not None]
    if not pairs:
        return "–"
    leak = sum(p[0] for p in pairs) / len(pairs)
    truth = sum(p[1] for p in pairs) / len(pairs)
    text = f"{leak:.2f} / {truth:.2f}"
    return text if len(pairs) == len(by_seed) else f"{text} ({len(pairs)}/{len(by_seed)})"


def _results(
    cell: Cell, records: list[dict[str, Any]], threads: int
) -> list[tuple[str, dict[str, Any] | None]]:
    """(label, hyperparameters) of the rows of a cell: base, after --tune, after --tune-val."""
    out: list[tuple[str, dict[str, Any] | None]] = [("bazowe", base_hparams(cell))]
    winner = pick_winner(cell, records, threads) if _was_tuned(records, cell, threads) else None
    if winner is not None:
        out.append((_tuned_label(winner), winner))
    if val_tunable(cell):
        out.append(_val_result(cell, records, threads))
    return out


def _table(
    ref_data: dict[str, Any],
    cells: list[Cell],
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
    with_k: bool,
    with_leak: bool = False,
) -> list[str]:
    k_head = " | k" if with_k else ""
    k_sep = "|---" if with_k else ""
    leak_head = " Wyciek (leak / leak_truth) |" if with_leak else ""
    leak_sep = "---|" if with_leak else ""
    lines = [
        f"| Dataset | Wariant{k_head} | Hiperparametry | Nasze (średnia ± std) | n "
        f"| Paper (± σ) | Tolerancja | Status |{leak_head}",
        f"|---|---{k_sep}|---|---|---|---|---|---|{leak_sep}",
    ]
    for cell in cells:
        rows: list[tuple[str, Series, Failures, str | None]] = []
        for label, hp in _results(cell, records, threads):
            h = None if hp is None else hp_hash(hp)
            s = {} if h is None else series(records, cell.cell_id, h, threads)
            failed = {} if h is None else failures(records, cell.cell_id, h, threads)
            leak = None
            if with_leak:  # only the local cells have leak fields
                leak = _leak(records, cell, hp, threads, seeds) if val_tunable(cell) else ""
            rows.append((label, s, failed, leak))
        for k in cell.k_values:
            for label, s, failed, leak in rows:
                lines.append(_row(ref_data, cell, k, s, seeds, label, failed, leak))
    return lines


AGREEING: set[Status] = {"ZGODNE", "LEPSZE"}


def _agrees(
    ref_data: dict[str, Any],
    cell: Cell,
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
    hp: dict[str, Any] | None,
) -> bool:
    """Whether the runs of `hp` have status ZGODNE or LEPSZE for every k of the cell."""
    if hp is None:
        return False
    h = hp_hash(hp)
    s = series(records, cell.cell_id, h, threads)
    statuses = series_status(ref_data, cell, s, seeds, failures(records, cell.cell_id, h, threads))
    return all(st in AGREEING for st in statuses.values())


def _local_balance(
    ref_data: dict[str, Any],
    cells: list[Cell],
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
) -> list[str]:
    """Agreeing local Table 1 cells: base, the best of base and --tune, and --tune-val."""
    local = [c for c in cells if val_tunable(c)]
    if not local:
        return []
    base = tuned = val = 0
    for c in local:
        base_ok = _agrees(ref_data, c, records, seeds, threads, base_hparams(c))
        winner = pick_winner(c, records, threads) if _was_tuned(records, c, threads) else None
        base += base_ok
        tuned += base_ok or _agrees(ref_data, c, records, seeds, threads, winner)
        val += _agrees(ref_data, c, records, seeds, threads, _val_result(c, records, threads)[1])
    n = len(local)
    return [
        "Bilans komórek lokalnych (inst-samp i inst-pe); komórka jest zgodna, gdy ma status "
        "ZGODNE albo LEPSZE:",
        "",
        f"- Tab. 1 lokalne, bazowe hiperparametry: {base} / {n}",
        f"- Tab. 1 lokalne, najlepsze z bazowych i po strojeniu na teście (optymistyczne): "
        f"{tuned} / {n}",
        f"- Tab. 1 lokalne, strojenie na walidacji: {val} / {n}",
        "",
    ]


def _fig2(
    ref_data: dict[str, Any],
    cells: list[Cell],
    records: list[dict[str, Any]],
    threads: int,
) -> list[str]:
    lines = [
        "| Dataset | Średnie wagi (po seedach) | Σσ (nasze) | Paper |",
        "|---|---|---|---|",
    ]
    sum_std: dict[str, float] = {}
    for cell in cells:
        if cell.table != "table1" or cell.variant != "global" or cell.dataset not in SYN_GLOBAL:
            continue
        h = hp_hash(base_hparams(cell))
        newest: dict[int, dict[str, Any]] = {}  # seed -> newest record (a --force rerun replaces)
        for r in sorted(records, key=lambda r: str(r.get("timestamp", ""))):
            if (
                r["cell_id"] == cell.cell_id
                and r["hp_hash"] == h
                and r["threads"] == threads
                and "dirichlet" in r
            ):
                newest[int(r["seed"])] = r
        dirs = [newest[s]["dirichlet"] for s in sorted(newest)]
        paper = ref_data["fig2"].get(cell.dataset, {})
        paper_parts = []
        if "weights" in paper:
            paper_parts.append("wagi " + ", ".join(f"{w:.4f}" for w in paper["weights"]))
        if "sum_std" in paper:
            paper_parts.append(f"Σσ = {paper['sum_std']}")
        if not dirs:
            lines.append(f"| {DATASET_LABEL[cell.dataset]} | – | – | {'; '.join(paper_parts)} |")
            continue
        n = len(dirs)
        means = [sum(d["mean"][i] for d in dirs) / n for i in range(len(dirs[0]["mean"]))]
        sum_std[cell.dataset] = sum(d["sum_std"] for d in dirs) / n
        lines.append(
            f"| {DATASET_LABEL[cell.dataset]} | {', '.join(f'{m:.4f}' for m in means)} "
            f"| {sum_std[cell.dataset]:.3f} | {'; '.join(paper_parts)} |"
        )
    if "orange_skin" in sum_std and "nonlinear_additive" in sum_std:
        more = sum_std["nonlinear_additive"] > sum_std["orange_skin"]
        lines += [
            "",
            "Teza papera (Syn3 ma większą niepewność niż Syn2, Σσ 0.49 vs 0.25): "
            + ("**potwierdzona**" if more else "**niepotwierdzona**")
            + f" (nasze Σσ: Syn3 = {sum_std['nonlinear_additive']:.3f}, "
            f"Syn2 = {sum_std['orange_skin']:.3f}).",
        ]
    return lines


def _mean_of(s: Series, k: int | None, seeds: list[int]) -> float | None:
    by_seed = s.get(k, {})
    values = [by_seed[x] for x in seeds if x in by_seed]
    return sum(values) / len(values) if values and len(values) == len(seeds) else None


ORACLE_COMMAND = "`uv run bif-reproduce --oracle`"


def _oracle_section(
    ref_data: dict[str, Any],
    cells: list[Cell],
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
    oracle: dict[str, Any] | None,
) -> list[str]:
    """Upper bound of the global accuracy per (dataset, k); statuses are not affected."""
    lines = [
        "## Tab. 2 – górna granica global (informacyjnie)",
        "",
        "Najlepsze accuracy osiągalne przez dowolny zbiór k cech w protokole ewaluacji `bif` "
        "(cechy spoza zbioru zastąpione średnią ze zbioru testowego, model g w trybie train). "
        "Gdy paper przekracza granicę, żaden ranking cech nie da jego wyniku w tym protokole. "
        "Statusy w Tab. 2 bez zmian.",
        "",
    ]
    usable = {
        (e["dataset"], e["k"]): e
        for e in (oracle or {}).get("entries", [])
        if e.get("g_checkpoint") == G_CHECKPOINTS.get(e["dataset"]) and e.get("threads") == threads
    }
    if not usable:
        return [
            *lines,
            f"Granica nie jest policzona dla tego modelu g i liczby wątków: {ORACLE_COMMAND}.",
        ]
    lines += [
        "| Dataset | k | Granica | Najlepsze cechy | Paper | Nasze global (bazowe / po strojeniu) | Uwaga |",
        "|---|---|---|---|---|---|---|",
    ]
    missing = False
    for cell in cells:
        if cell.table != "table2" or cell.variant != "global":
            continue
        base = series(records, cell.cell_id, hp_hash(base_hparams(cell)), threads)
        winner = pick_winner(cell, records, threads) if _was_tuned(records, cell, threads) else None
        tuned = series(records, cell.cell_id, hp_hash(winner), threads) if winner else None
        for k in cell.k_values:
            ref = paper_ref(ref_data, cell, k)
            ours_base = _mean_of(base, k, seeds)
            ours_tuned = _mean_of(tuned, k, seeds) if tuned is not None else None
            ours = " / ".join("–" if v is None else _fmt(v) for v in (ours_base, ours_tuned))
            entry = usable.get((cell.dataset, k))
            if entry is None:
                missing = True
                lines.append(
                    f"| {DATASET_LABEL[cell.dataset]} | {k} | – | – | {_fmt(ref.value)} | {ours} | brak granicy |"
                )
                continue
            bound = float(entry["bound"])
            note = "paper > granica (nieosiągalne w protokole kodu)" if ref.value > bound else ""
            feats = ", ".join(str(f) for f in entry["best_features"])
            lines.append(
                f"| {DATASET_LABEL[cell.dataset]} | {k} | {_fmt(bound)} | {feats} "
                f"| {_fmt(ref.value)} | {ours} | {note} |"
            )
    if missing:
        lines += ["", f"Brakujące granice: {ORACLE_COMMAND}."]
    return lines


def render(
    cells: list[Cell],
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
    oracle: dict[str, Any] | None = None,
) -> str:
    ref_data = load_reference()
    used = [r for r in records if r["threads"] == threads]
    commits = sorted({r["git_commit"] for r in used}) or ["–"]
    envs = sorted({r["env"] for r in used}) or ["–"]
    last = max((r["timestamp"] for r in used), default="–")
    by_table = {t: [c for c in cells if c.table == t] for t in ("table1", "table2", "mnist")}
    out = [
        "# Reprodukcja wyników BIF (arXiv:2010.13872v2, rozdz. 5)",
        "",
        "Plik generowany przez `uv run bif-reproduce --report` z `outputs/reproduction/results.jsonl`; "
        "nie edytować ręcznie.",
        "",
        f"- Commit(y): {', '.join(f'`{c}`' for c in commits)}",
        f"- Środowisko: {', '.join(f'`{e}`' for e in envs)}",
        f"- Wątki torch na przebieg: {threads}; seedy: {', '.join(map(str, seeds))}",
        f"- Ostatni przebieg: {last}",
        "",
        "Status: tolerancja = max(2·σ papera, próg); próg 0.02 dla MCC, 0.01 dla accuracy. "
        "**ZGODNE**: |średnia − paper| ≤ tolerancja; **LEPSZE**: powyżej; **ROZNICA**: poniżej; "
        "**BRAK**: niepełna seria seedów; **NIEUDANE**: choć jeden seed dał nieskończone "
        "przełączniki S (NaN/inf), kolumna n podaje ich liczbę, a średnia i std są tylko z "
        "udanych seedów. Warianty spoza `params.yml` używają hiperparametrów "
        "bazowych datasetu; „po strojeniu” to najlepsza konfiguracja siatki lr × alpha × epochs "
        "wybrana na seedzie 0 **na zbiorze testowym** (wynik optymistyczny).",
        "",
        "## Tabela 1 – dane syntetyczne (MCC; σ z Tab. 3)",
        "",
        "„na walidacji” (inst-samp i inst-pe, `--tune-val`) to najlepsza konfiguracja siatki "
        "autorów z 2020 dla wariantu, bez KL, wybrana po średnim MCC z seedów 0 i 1 na zbiorze "
        "walidacyjnym wydzielonym z części treningowej i policzona na zbiorze testowym dla "
        "wszystkich seedów. Wyciek: średnie `leak` / `leak_truth` udanych seedów wiersza; "
        "`leak` to suma po cechach modułów różnicy częstości wyboru cechy między klasami "
        "(k cech o największej ważności), `leak_truth` to samo dla prawdziwych cech; „–”: "
        "rekordy bez tych pól, w nawiasie liczba seedów z nimi, gdy nie mają ich wszystkie. "
        "Wyciek nie wpływa na statusy.",
        "",
        *_table(
            ref_data, by_table["table1"], records, seeds, threads, with_k=False, with_leak=True
        ),
        "",
        *_local_balance(ref_data, by_table["table1"], records, seeds, threads),
        "## Tabela 2 – dane rzeczywiste (accuracy na top-k cechach; σ z Tab. 5)",
        "",
        "Oba warianty local porównujemy z tym samym wierszem „Local” papera.",
        "",
        *_table(ref_data, by_table["table2"], records, seeds, threads, with_k=True),
        "",
        *_oracle_section(ref_data, by_table["table2"], records, seeds, threads, oracle),
        "",
        "## Tabela 4 / Rys. 3 – MNIST 3 vs 8 (post-hoc accuracy)",
        "",
        *_table(ref_data, by_table["mnist"], records, seeds, threads, with_k=True),
        "",
        "## Rys. 2 / Appendix C – rozkład wag globalnych (informacyjnie)",
        "",
        "Średnia i suma odchyleń rozkładu Dirichleta wariantu global (bez kryterium zgodności).",
        "",
        *_fig2(ref_data, by_table["table1"], records, threads),
        "",
    ]
    return "\n".join(out)


def write_report(text: str, path: Path = REPORT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
