# reproducibility Specification

## Purpose
Zapewnia powtarzalność eksperymentów BIF: opcjonalne seedowanie przebiegów i stałą wartość referencyjną, która wykrywa niezamierzoną zmianę obliczeń względem kodu z papera.

## Requirements

### Requirement: Opcja seed
Komendy `bif` i `bif-train` SHALL przyjmować `--seed N`. Podany seed MUST ustawić generatory `random`, `numpy` i `torch` na początku przebiegu; bez `--seed` żaden generator nie jest seedowany globalnie (zachowanie jak w kodzie z papera). Użyty seed lub jego brak SHALL być logowany na `INFO`.

#### Scenario: Ten sam seed
- **WHEN** użytkownik dwukrotnie uruchamia `uv run bif --dataset xor --seed 0`
- **THEN** oba przebiegi dają identyczny wynik MCC

#### Scenario: Bez seeda
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor` bez `--seed`
- **THEN** w logu pojawia się informacja o braku seeda, a wynik może się różnić między przebiegami

### Requirement: Domyślny seed MNIST
Komenda `bif-mnist` SHALL zachować domyślny `--seed 5` z kodu papera.

#### Scenario: MNIST bez podanego seeda
- **WHEN** użytkownik uruchamia `uv run bif-mnist` bez `--seed`
- **THEN** przebieg używa seeda 5

### Requirement: Niezmienność obliczeń
Zmiany porządkowe MUST NOT zmieniać algorytmu, domyślnych hiperparametrów ani kolejności zużycia RNG. Wartością referencyjną jest MCC dla xor z `--seed 0`, zapisane osobno dla każdej maszyny w pliku referencji w repozytorium. Kluczem jest odcisk środowiska: system, architektura, procesor, wersja torch i liczba wątków torch. Wynik zależy od tych czynników przez kolejność redukcji float. Historyczna wartość z maszyny autora refaktoru (commit `6b2dbb1`) to 0.3476388888888889. Nową maszynę dodaje się jawnie, uruchamiając kod, o którym wiadomo, że nie zmienia wyników.

#### Scenario: Wartość referencyjna xor
- **WHEN** na maszynie zapisanej w pliku referencji uruchomiono `bif --dataset xor --seed 0` z domyślnymi parametrami
- **THEN** zalogowane MCC jest dokładnie równe wartości zapisanej dla tego odcisku środowiska

#### Scenario: Maszyna bez referencji
- **WHEN** test wartości referencyjnej jest uruchamiany na maszynie, której odcisku nie ma w pliku referencji
- **THEN** test jest pomijany z komunikatem, jak dopisać referencję, i nie przechodzi po cichu

#### Scenario: Dopisanie referencji
- **WHEN** użytkownik uruchamia test z jawnym przełącznikiem zapisu referencji
- **THEN** wartość MCC i odcisk środowiska zostają dopisane do pliku referencji, bez nadpisywania istniejących wpisów
### Requirement: Seria przebiegów
`bif --runs_num N` (domyślnie 1) SHALL wykonać N przebiegów w jednym procesie z seedami `s, s+1, …, s+N-1`, gdzie `s` to `--seed`, a gdy go nie podano i N > 1, `s = 0`. Przy N = 1 seed MUST pozostać taki, jak podano (także brak seeda).

#### Scenario: Pięć przebiegów od seeda 0
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --runs_num 5 --seed 0`
- **THEN** wykonuje się 5 przebiegów z seedami 0..4, a pierwszy daje MCC 0.3476388888888889

#### Scenario: Seria bez seeda
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --runs_num 3`
- **THEN** przebiegi używają seedów 0, 1, 2

### Requirement: Podsumowanie serii
Po serii z N > 1 komenda SHALL zalogować na `INFO` linię `<metryka> over N runs (seeds a..b): mean ± std [wartości]`, gdzie metryka to `mcc` dla datasetów syntetycznych i `accuracy` dla rzeczywistych, a odchylenie standardowe liczone jest z `ddof=1`.

#### Scenario: Linia podsumowania
- **WHEN** zakończy się seria `--runs_num 2 --seed 0` dla xor
- **THEN** log zawiera linię zaczynającą się od `mcc over 2 runs (seeds 0..1):`

### Requirement: Seed w nazwach artefaktów
Przy ustawionym seedzie nazwy checkpointów przełączników i rankingów globalnych MUST kończyć się sufiksem `_seed_N` przed rozszerzeniem, tak by przebiegi z różnymi seedami się nie nadpisywały. Bez seeda nazwy SHALL pozostać takie jak w kodzie papera.

#### Scenario: Różne seedy
- **WHEN** seria zapisuje przełączniki dla seedów 0 i 1
- **THEN** w `outputs/checkpoints_bif/` istnieją osobne pliki kończące się `_seed_0.pt` i `_seed_1.pt`

#### Scenario: Bez seeda
- **WHEN** pojedynczy przebieg działa bez `--seed`
- **THEN** nazwy plików nie zawierają sufiksu `_seed_`

### Requirement: Seed w wierszach wyników
Każdy wiersz dopisywany do CSV wyników w `outputs/results/` MUST kończyć się kolumną z seedem przebiegu albo `-`, gdy seed nie był ustawiony.

#### Scenario: Wiersz z seedem
- **WHEN** przebieg xor z `--seed 7` dopisuje wynik do `grad_results_xor.csv`
- **THEN** ostatnia kolumna tego wiersza to `7`
