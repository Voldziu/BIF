# Spec Delta

## Purpose

Zapewnia powtarzalność eksperymentów BIF: opcjonalne seedowanie przebiegów i stałą wartość referencyjną, która wykrywa niezamierzoną zmianę obliczeń względem kodu z papera.

## ADDED Requirements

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
Zmiany porządkowe MUST NOT zmieniać algorytmu, domyślnych hiperparametrów ani kolejności zużycia RNG. Wartością referencyjną jest xor z `--seed 0` (równoważnie `torch.manual_seed(0)` na commicie `6b2dbb1`): MCC = 0.3476388888888889.

#### Scenario: Wartość referencyjna xor
- **WHEN** uruchomiono `bif --dataset xor --seed 0` z domyślnymi parametrami
- **THEN** zalogowane MCC wynosi dokładnie 0.3476388888888889
