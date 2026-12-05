# Design

## Context

Motywacja: patrz proposal.md, sekcja Why. Wymaganie: `specs/paper-reproduction/spec.md`.

Protokół ewaluacji global dla danych rzeczywistych to `featimp.test_pruned` z `switch_nn = 0`:
- cechy spoza top-k rankingu (`np.argsort(S)[:-k]`) są zastępowane średnią kolumny z `X_test`;
- nowy `FC` jest ładowany z pliku modelu g i **nie** jest przełączany w tryb eval, więc BatchNorm normalizuje statystykami całego zmodyfikowanego zbioru testowego;
- accuracy to `sum(argmax == y_test) / len(y_test)`.

Dane adult i credit nie zależą od seeda (loadery same ustawiają `np.random.seed(0)` i `random_state=0`), a ewaluacja nie zużywa RNG. Granica jest więc jedna na (dataset, k, model g, liczba wątków torch).

Koszt z eksploracji (2 wątki, M5 Pro): adult 14 cech, 2002 zbiory dla k = 5, 3 s; credit 29 cech, 118755 zbiorów dla k = 5, 37 s. Wartości: adult 0.7757 / 0.8294 / 0.8379, credit 0.9445 / 0.9625 / 0.9670 (k = 1 / 3 / 5).

## Goals / Non-Goals

**Goals:**
- Dokładna granica (pełny przegląd, nie heurystyka) w protokole identycznym z `test_pruned`, bit w bit.
- Jednorazowe liczenie poza `--report`: raport zostaje szybki i deterministyczny dla danych plików.

**Non-Goals:**
- Granica dla wariantów local, Tab. 1, MNIST.
- Zmiana protokołu ewaluacji `bif`.

## Decisions

**1. Własna funkcja oceny zbioru w `bif.reproduce.oracle`, a nie wołanie `test_pruned`.**
`test_pruned` przy każdym wywołaniu wczytuje `.npy`, buduje model i tworzy katalogi, co przy 118k zbiorach daje minuty narzutu. `evaluate_subset(model, X_test, mu, y_test, keep)` używa jednego modelu w trybie train i `torch.where(mask, X, mu)`. Wartości wejścia są kopiowane bez arytmetyki, więc wejście modelu jest identyczne co do bitu z wejściem z `test_pruned`. Zgodność pilnuje test na kilku zbiorach cech (zbiór na początku rankingu S zbudowanego tak, by `argsort` dał ten zbiór jako top-k).
Odrzucone: heurystyka zachłanna dla k = 3, 5, bo nie jest górną granicą. Wektoryzacja wielu zbiorów w jednym przebiegu też odpada: BatchNorm w trybie train liczy statystyki po całym batchu, więc zbiory nie mogą dzielić wywołania.

**2. Liczenie na żądanie `bif-reproduce --oracle`, wynik w `outputs/reproduction/oracle.json`.**
Plik leży obok pliku wyników (`<--results>.parent / "oracle.json"`). Zawiera wpis na (dataset, k): `bound`, `best_features` (indeksy kolumn), `g_checkpoint`, `n_test`, `n_subsets`, `threads` (z `--threads-per-job`), `git_commit`, `timestamp`, oraz pole `protocol` z opisem protokołu. Remisy rozstrzyga pierwszy zbiór w kolejności `itertools.combinations`. `--oracle` nadpisuje plik w całości: to wynik deterministyczny, więc historia nie jest potrzebna. Opcja działa niezależnie od `--cells` i `--tune`; razem z `--report` liczy najpierw granicę, potem raport.
Odrzucone: rekordy w `results.jsonl`. Granica nie jest przebiegiem komórki (nie ma seeda ani hiperparametrów) i komplikowałaby `series`, `pending` oraz statusy.

**3. Sekcja raportu pod Tab. 2.**
`render` dostaje opcjonalny argument `oracle` (słownik z pliku albo `None`); `cli` wczytuje plik. Sekcja „Tab. 2 – górna granica global (informacyjnie)” ma kolumny: Dataset | k | Granica | Najlepsze cechy | Paper | Nasze global (bazowe / po strojeniu) | Uwaga. Nasze wartości to średnie po seedach z tych samych serii co w Tab. 2 (`series`/`pick_winner`). Uwaga „paper > granica (nieosiągalne w protokole kodu)” pojawia się, gdy wartość papera jest ostro większa od granicy.
Wpis z innym `g_checkpoint` niż `G_CHECKPOINTS[dataset]` albo z inną liczbą wątków niż raport jest pomijany, tak jak przy rekordach. Bez użytecznych wpisów sekcja podaje komendę `uv run bif-reproduce --oracle`. Statusy w Tab. 2 się nie zmieniają.

## Risks / Trade-offs

- [Liczba wątków torch zmienia sumy w BatchNorm, a przy remisach argmax także accuracy] → granica zapisana z liczbą wątków i porównywana tylko z raportem o tej samej liczbie, tak jak rekordy.
- [Brak credit lokalnie] → `--oracle` pomija dataset bez danych z ostrzeżeniem i liczy resztę. Sekcja pokazuje wtedy komendę dla brakującego datasetu.
- [Czas ok. 45 s rośnie kombinatorycznie z liczbą cech] → dotyczy tylko adult/credit i k ≤ 5. Intrusion (spoza macierzy) nie jest liczony.

## Weryfikacja zgodności wyników

- Żadna wartość ani status w Tab. 1, 2, 4 i na Rys. 2 się nie zmienia: diff raportu przed i po wdrożeniu (bez `oracle.json`) pokazuje tylko nową sekcję z komendą.
- Test zgodności `evaluate_subset` z `featimp.test_pruned` (identyczne accuracy) dla adult, k = 1, 3, 5, na zbiorach z eksploracji ((10,), (4, 5, 10), (4, 5, 10, 11, 12)).
- Po `--oracle` przy 2 wątkach granice równe pomiarowi z eksploracji: adult 0.7757 / 0.8294 / 0.8379, credit 0.9445 / 0.9625 / 0.9670, najlepsze zbiory adult (10,), (4, 5, 10), (4, 5, 10, 11, 12); credit (13,), (1, 9, 13), (1, 4, 9, 13, 16).
- Referencja xor bez zmian (`tests/test_smoke.py`).
