# Tasks

Śledzenie w GitHub Issues: zmiana #3, grupy zadań jako zgłoszenia podrzędne (numer przy nagłówku grupy). Zgłoszenie zamyka się, gdy cała grupa jest odhaczona.

## 1. Kandydaci i koszt (#4)

- [x] 1.1 Sieci `cnn-local`, `cnn-neigh`, `cnn-wide` z parametrem szerokości kanałów (pełna i połowa) oraz wąskie MLP w `src/bif/mnist/`, o interfejsie z decyzji 1 (784 na wejściu, 784 na wyjściu, 49 wyników powielonych 4x4). Weryfikacja: test, że każda sieć zwraca tensor (batch, 784), w którym 16 pikseli jednej łatki ma tę samą wartość; test scenariusza „Pole recepcyjne sieci lokalnej” (zmiana piksela spoza łatki nie zmienia jej wyniku w `cnn-local`, a zmienia w `mlp-paper`).
- [x] 1.2 Rejestr 13 kandydatów po nazwie (tabela z decyzji 2), z `mlp-paper` wskazującym na obecną sieć i `global` na `MnistGlobalPatches`. Weryfikacja: test, że rejestr ma dokładnie 13 nazw z design.md, a nieznana nazwa daje błąd z listą nazw.
- [x] 1.3 Koszt kandydata: liczba parametrów i analityczne mnożenia-dodawania wg decyzji 3. Weryfikacja: test parametryzowany po 13 kandydatach porównuje obie liczby z tabelą z decyzji 2, a liczbę parametrów dodatkowo z sumą `numel` uczonych parametrów modułu.
- [x] 1.4 Opcja `--importance-network` w `bif-mnist` z domyślną architekturą z papera; dotychczasowe flagi `--big-selector` bez zmiany zachowania. Weryfikacja: test scenariusza „Nieznana nazwa”; `uv run bif-mnist --switch-epochs 1 --classifier-epochs 1 --importance-network cnn-local` kończy się bez błędu; README opisuje opcję i komenda z README działa tak, jak zapisano.

## 2. Wspólny model g i podział walidacyjny (#5)

- [x] 2.1 Podział walidacyjny w loaderze MNIST: 20% części treningowej, losowany osobnym generatorem zależnym od seeda, wyłączony domyślnie. Weryfikacja: test, że bez podziału dane i kolejność są identyczne jak przed zmianą (ten sam seed), że z podziałem części treningowa i walidacyjna są rozłączne i sumują się do całości oraz że włączenie podziału nie zmienia stanu globalnego RNG.
- [x] 2.2 Model g wyznaczany raz na (seed, podział) w kolejności z papera i współdzielony między kandydatami; przed utworzeniem sieci kandydata RNG ustawiane na wartość pochodną seeda (decyzja 4). Weryfikacja: test scenariusza „Ten sam model g” na skróconym uczeniu (wagi g identyczne dla dwóch kandydatów); test, że dwa przebiegi tego samego kandydata i seeda dają identyczne accuracy.
- [x] 2.3 Ewaluacja na walidacji: accuracy post hoc dla k = 1..5 liczone na części walidacyjnej zamiast testowej, tym samym klasyfikatorem post hoc. Weryfikacja: test na skróconym uczeniu, że przebieg z podziałem zwraca pięć wartości policzonych na liczbie próbek równej rozmiarowi walidacji.

## 3. Przebieg eksperymentu (#6)

- [x] 3.1 Moduł eksperymentu: specyfikacje przebiegów obu etapów (siatka learning rate na walidacji dla seedów 0 i 1; wybrany learning rate na teście dla seedów 0..4) oraz wiersz papera ścieżką `bif-mnist` bez zmian. Weryfikacja: test, że dla 13 kandydatów powstaje 78 przebiegów etapu 1, a po podaniu zwycięzców siatki 65 przebiegów etapu 2 i 5 przebiegów wiersza papera.
- [x] 3.2 Rekord wyniku: kandydat, learning rate, etap, seed, k, accuracy, parametry, mnożenia-dodawania, czas uczenia sieci ważności, strata po każdej epoce, wyciek, wątki, odcisk środowiska, znacznik czasu; zapis i wznawianie przez `bif.reproduce.store` w `outputs/importance-network/results.jsonl`. Weryfikacja: test scenariusza „Wznowienie po przerwaniu” z podmienionym uczeniem (drugi start liczy tylko brakujące przebiegi; `--force` liczy wszystkie).
- [x] 3.3 Wyciek etykiety: maska n x 49 wybranych łatek dla każdego k przekazana do `class_gap` (decyzja 8). Weryfikacja: test scenariusza „Ten sam wybór w obu klasach” (wyciek 0) oraz przypadku rozłącznych łatek między klasami (wyciek 2k).
- [x] 3.4 Wybór learning rate: najwyższa średnia accuracy po seedach etapu 1 i k = 1..5, przy remisie mniejsza wartość; niepełna siatka nie daje zwycięzcy. Weryfikacja: testy scenariuszy „Wybór i przebieg końcowy” i „Remis” na spreparowanych rekordach.
- [x] 3.5 Komenda `bif-importance-network` (`--list`, wybór kandydatów, `--seeds`, `--jobs`, `--threads-per-job`, `--force`) i wpis w `[project.scripts]`. Weryfikacja: `uv run bif-importance-network --list` wypisuje 13 kandydatów z kosztem i nie uczy modeli (scenariusz „Lista kandydatów”); README opisuje komendę i przykłady z README działają tak, jak zapisano.

## 4. Kryterium, zwycięzca i raport (#7)

- [x] 4.1 Kryterium jakości względem strojonego `mlp-paper` (decyzja 6) z użyciem istniejącej funkcji statusu. Weryfikacja: testy scenariuszy „Kandydat w tolerancji” (referencja 0.975 ± 0.006, kandydat 0.965 → spełnia) i „Kandydat poniżej tolerancji dla jednego k”.
- [x] 4.2 Wybór zwycięzcy (decyzja 7). Weryfikacja: testy scenariuszy „Obie miary się rozchodzą” (`mlp-30` wygrywa z `cnn-neigh`) i „Brak zwycięzcy”; test, że referencja i wiersz papera nie mogą wygrać.
- [x] 4.3 Raport `docs/importance-network/mnist-architecture.md` przez `--report`: tabela kandydatów posortowana po mnożeniach-dodawaniach, wiersz papera, referencja, zwycięzca, wykres accuracy względem kosztu w obu miarach; kandydat bez kompletu wyników ma status BRAK. Weryfikacja: testy raportu na spreparowanych rekordach (komplet wyników, brak wyników kandydata, wysoki wyciek nie zmienia statusu); raport jest deterministyczny dla tego samego pliku wyników.

## 5. Uruchomienie i integracja (#8)

- [x] 5.1 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą, w tym referencja xor (`--seed 0`, MCC = 0.3476388888888889).
- [x] 5.2 Tab. 4 bez zmian: `uv run bif-reproduce --cells mnist --force` do tymczasowego pliku wyników, 2 wątki. Weryfikacja: wartości dla seedów 0..4 i k = 1..5 identyczne z `outputs/reproduction/results.jsonl` (seed 0: 0.7913306451612904, 0.9390120967741935, 0.9788306451612904, 0.9858870967741935, 0.9863911290322581); `uv run bif-reproduce --report` nie zmienia `docs/reproduction/bif-paper-results.md`.
- [x] 5.3 Pełny eksperyment: `uv run bif-importance-network` (oba etapy, 2 wątki) i `--report`. Weryfikacja: wiersz papera ma dla każdego seeda wartości identyczne z Tab. 4 (scenariusz „Zgodność z Tab. 4”); raport zawiera 13 kandydatów, referencję i zwycięzcę albo stwierdzenie jego braku; w `git status` z `outputs/` nic się nie pojawia.
- [x] 5.4 Wnioski z eksperymentu dopisane ręcznie pod wygenerowanym raportem w osobnym pliku `docs/importance-network/wnioski.md`: który kandydat wygrał, jak koszt ma się do jakości, czy wyciek maleje z polem recepcyjnym. Weryfikacja: plik odwołuje się do liczb z wygenerowanego raportu i nie jest nadpisywany przez `--report`.

## Workflow follow-up

- Zarchiwizować change (`/opsx:archive`) i zacommitować razem z archiwum.
- Następna zmiana: rozmiar łatki 1..7 (eksperyment B), z siecią `mlp-paper` i zwycięzcą tego eksperymentu.
