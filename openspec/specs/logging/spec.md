# logging Specification

## Purpose
Określa, jak kod raportuje postęp, wyniki i diagnostykę: wyniki widoczne w konsoli, pełne szczegóły w jednym pliku logu.

## Requirements

### Requirement: Logowanie zamiast print
Kod pakietu `bif` MUST NOT używać `print`; całe raportowanie SHALL odbywać się przez loggery w hierarchii `bif.*`, także dla modułów uruchamianych jako skrypt.

#### Scenario: Brak print w pakiecie
- **WHEN** przeszukuje się `src/bif` pod kątem wywołań `print(`
- **THEN** nie ma żadnych wystąpień

### Requirement: Konsola i plik logu
Logi SHALL trafiać do konsoli od poziomu `INFO` oraz do pliku `outputs/logs/bif.log` od poziomu `DEBUG`, w formacie `czas poziom nazwa: komunikat`. Plik MUST być dopisywany (wszystkie przebiegi w jednym pliku), a handlery konfigurowane tylko raz na proces.

#### Scenario: Przebieg zapisuje log
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor`
- **THEN** konsola pokazuje m.in. linię `mcc: ...`, a `outputs/logs/bif.log` zawiera te same linie oraz szczegóły na poziomie `DEBUG`

#### Scenario: Wielokrotne pobranie loggera
- **WHEN** wiele modułów pobiera logger w jednym procesie
- **THEN** każdy komunikat pojawia się w konsoli i pliku dokładnie raz

### Requirement: Poziomy komunikatów
Wyniki (mcc, accuracy, mean median rank), postęp treningu i informacje o zapisie/wczytaniu plików SHALL być logowane na `INFO`; zrzuty tensorów, argumenty i kształty na `DEBUG`; sytuacje podejrzane numerycznie (NaN w phi, zerowa suma próbek gamma) na `WARNING`.

#### Scenario: Ostrzeżenie numeryczne
- **WHEN** podczas treningu przełączników część wartości phi jest NaN
- **THEN** komunikat jest logowany na poziomie `WARNING`
