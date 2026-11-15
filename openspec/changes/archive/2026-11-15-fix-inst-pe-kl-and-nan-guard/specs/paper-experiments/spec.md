# Spec Delta

## ADDED Requirements

### Requirement: Nieskończone przełączniki
Komenda `bif` SHALL sprawdzać, czy przełączniki S (wektor globalny albo ważności lokalne dla zbioru testowego) są skończone, zanim policzy MCC lub accuracy. Gdy S zawiera NaN albo ±inf, przebieg MUST zakończyć się jawnym błędem z nazwą datasetu i liczbą nieskończonych wartości. Nie wolno wtedy logować ani zapisywać metryki. Dla skończonego S wynik MUST być taki sam jak bez sprawdzenia.

#### Scenario: NaN w przełącznikach lokalnych
- **WHEN** trening sieci ważności doprowadził do NaN w wagach, więc S dla zbioru testowego zawiera NaN
- **THEN** `bif` kończy się błędem nieskończonych przełączników, nie loguje MCC i nie dopisuje wiersza do pliku wyników CSV

#### Scenario: Skończone przełączniki
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --seed 0`
- **THEN** MCC jest równe wartości referencyjnej dla tego środowiska z `tests/reference_values.json`
