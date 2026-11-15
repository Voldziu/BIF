# ruff: noqa: RUF001  # the Polish report text uses typographic characters on purpose
"""Markdown report comparing our BIF results with the paper (deterministic for a given JSONL)."""

from pathlib import Path
from typing import Any

from bif.checkpoints import G_CHECKPOINTS
from bif.paths import ROOT
from bif.reproduce.cells import SYN_GLOBAL, SYN_NAMES, Cell, base_hparams
from bif.reproduce.criterion import Status, load_reference, status, tolerance
from bif.reproduce.results import Failures, Series, failures, paper_ref, pick_winner, series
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
) -> str:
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
    return (
        f"| {DATASET_LABEL[cell.dataset]} | {VARIANT_LABEL[cell.variant]}{k_col} | {hp_label} "
        f"| {ours} | {n_col} | {_fmt(ref.value)} ± {sigma} "
        f"| {_fmt(tolerance(ref.sigma, cell.metric))} | **{st}** |"
    )


def _tuned_label(hp: dict[str, Any]) -> str:
    return f"po strojeniu (lr={hp['lr']}, alpha={hp['alpha']}, epochs={hp['epochs']})"


def _was_tuned(records: list[dict[str, Any]], cell: Cell, threads: int) -> bool:
    return any(
        r["cell_id"] == cell.cell_id and r["hp_source"] == "grid" and r["threads"] == threads
        for r in records
    )


def _table(
    ref_data: dict[str, Any],
    cells: list[Cell],
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
    with_k: bool,
) -> list[str]:
    k_head = " | k" if with_k else ""
    k_sep = "|---" if with_k else ""
    lines = [
        f"| Dataset | Wariant{k_head} | Hiperparametry | Nasze (średnia ± std) | n "
        "| Paper (± σ) | Tolerancja | Status |",
        f"|---|---{k_sep}|---|---|---|---|---|---|",
    ]
    for cell in cells:
        base_hash = hp_hash(base_hparams(cell))
        base = series(records, cell.cell_id, base_hash, threads)
        base_failed = failures(records, cell.cell_id, base_hash, threads)
        winner = pick_winner(cell, records, threads) if _was_tuned(records, cell, threads) else None
        for k in cell.k_values:
            lines.append(_row(ref_data, cell, k, base, seeds, "bazowe", base_failed))
            if winner is not None:
                tuned_hash = hp_hash(winner)
                tuned = series(records, cell.cell_id, tuned_hash, threads)
                tuned_failed = failures(records, cell.cell_id, tuned_hash, threads)
                lines.append(
                    _row(ref_data, cell, k, tuned, seeds, _tuned_label(winner), tuned_failed)
                )
    return lines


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
        *_table(ref_data, by_table["table1"], records, seeds, threads, with_k=False),
        "",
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
