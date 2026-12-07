# Proposal

## Why

Sieć ważności w eksperymencie MNIST 3 vs 8 to MLP 784-300-300-49 z 341 749 parametrami. To więcej niż ma wyjaśniany model g (327 301). Nie wiadomo, ile z tej pojemności jest potrzebne, żeby wskazać właściwe łatki.

Tab. 4 jest odtworzona (5/5 komórek ZGODNE na 5 seedach), więc mamy punkt odniesienia. Można na nim sprawdzić, czy mniejsza i szybsza sieć ważności, w szczególności konwolucyjna, daje tę samą jakość wyjaśnień. To pierwszy eksperyment wykraczający poza paper i podstawa do późniejszego badania rozmiaru łatki oraz większych obrazów.

## What Changes

- Nowy eksperyment „architektura sieci ważności” na MNIST 3 vs 8 przy łatkach 4x4. Zmienia się tylko sieć ważności i jej learning rate. Model g, klasyfikator oceny post hoc, point estimate bez KL, liczba epok i zadanie zostają jak w paperze.
- 13 kandydatów:
  - obecny MLP (784-300-300-49);
  - MLP z jedną warstwą ukrytą o szerokości 300, 100, 30, 10 i 3;
  - trzy sieci konwolucyjne o rosnącym polu recepcyjnym (łatka, sąsiedztwo, szeroki kontekst), każda w pełnej i w połowie szerokości kanałów;
  - globalne łatki (49 parametrów, ten sam ranking łatek dla każdego obrazu) jako dolna granica.
- Koszt kandydata to liczba parametrów i liczba mnożeń-dodawań na jedno wyjaśnienie. Czas uczenia jest podawany pomocniczo.
- Każdy kandydat dostaje siatkę learning rate (1e-3, 3e-3, 1e-2) wybieraną na podziale walidacyjnym wydzielonym ze zbioru treningowego. Zbiór testowy nie bierze udziału w wyborze.
- Kryterium jakości: accuracy post hoc dla każdego k = 1..5 nie niższe od strojonego obecnego MLP o więcej niż max(2·σ, 0.01), na 5 seedach.
- Zwycięzca: kandydat spełniający kryterium z najmniejszą liczbą mnożeń-dodawań; przy remisie decyduje liczba parametrów. Raport pokazuje wszystkich kandydatów w obu miarach kosztu.
- Wyciek etykiety (różnica w wyborze łatek między klasami) jest raportowany diagnostycznie i nie wpływa na status.
- Komenda `bif-mnist` dostaje opcję wyboru sieci ważności; wartość domyślna to architektura z papera.
- Nowa komenda `bif-importance-network` uruchamia eksperyment i generuje osobny raport `docs/importance-network/mnist-architecture.md`. Surowe wyniki trafiają do `outputs/importance-network/`.

Poza zakresem: inne rozmiary łatek (osobna, następna zmiana), ponowne uruchomienie L2X i INVASE z sieciami konwolucyjnymi, większe zbiory obrazów, wariant z samplingiem i KL.

**Wpływ na wyniki eksperymentów:** wyniki z papera się nie zmieniają. Tab. 4 (MNIST 3 vs 8) liczy się domyślną architekturą i daje te same wartości co dotąd; raport reprodukcji i bilans 22/38 pozostają bez zmian. Referencja xor (`--seed 0`, MCC = 0.3476388888888889) bez zmian. Nowe wyniki nie mają odpowiednika w paperze i trafiają do osobnego raportu.

## Capabilities

### New Capabilities

- `importance-network-experiments`: eksperymenty nad architekturą sieci ważności poza paperem: zestaw kandydatów, miary kosztu, stałe warunki porównania, strojenie na walidacji, kryterium jakości względem własnej referencji, wybór zwycięzcy i osobny raport.

### Modified Capabilities

Brak. Domyślne zachowanie `bif-mnist` i komórki Tab. 4 w `bif-reproduce` pozostają bez zmian, więc wymagania `paper-experiments` i `paper-reproduction` się nie zmieniają.

## Impact

- Kod: `src/bif/mnist/` (nowe sieci ważności, wybór architektury, podział walidacyjny, współdzielony model g); nowy moduł eksperymentu z komendą `bif-importance-network`; ponowne użycie zapisu wyników i klasy `class_gap` z `src/bif/reproduce/`.
- `pyproject.toml`: nowy wpis w `[project.scripts]`. Bez nowych zależności.
- Testy: liczby parametrów i mnożeń-dodawań kandydatów, zgodność wiersza referencyjnego z Tab. 4, identyczność modelu g między kandydatami, kryterium i wybór zwycięzcy, raport.
- Dane: `outputs/importance-network/results.jsonl` (gitignored), generowany `docs/importance-network/mnist-architecture.md`.
- Dokumentacja: README (nowa komenda), `GLOSSARY.md` już zawiera użyte pojęcia.
- Czas: około 150 przebiegów MNIST po mniej więcej 8 s każdy (szacunek z `bif.reproduce.memory`), czyli rząd 20 minut na jednym procesie.
