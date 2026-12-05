# Spec Delta

## ADDED Requirements

### Requirement: Górna granica global (informacyjnie)
Na żądanie (`bif-reproduce --oracle`) komenda SHALL policzyć dla adult i credit oraz k = 1, 3, 5 dokładną górną granicę accuracy wariantu global: maksimum po wszystkich zbiorach k cech w protokole ewaluacji `bif`. Raport MUST pokazywać granicę, najlepszy zbiór cech, wartość papera i nasz wynik oraz oznaczać przypadek, gdy paper przekracza granicę. Statusów komórek to nie zmienia.

#### Scenario: Paper powyżej granicy
- **WHEN** granica dla adult global k = 1 wynosi 0.776, a paper podaje 0.782
- **THEN** raport oznacza ten wiersz jako nieosiągalny w protokole z kodu, a status komórki adult global k = 1 pozostaje taki jak bez granicy

#### Scenario: Zgodność z ewaluacją bif
- **WHEN** zbiór k cech zostaje oceniony przez liczenie granicy i przez ewaluację `bif` z rankingiem globalnym, w którym te cechy są na pierwszych k miejscach
- **THEN** obie dają identyczne accuracy

#### Scenario: Brak policzonej granicy
- **WHEN** użytkownik generuje raport, a granica nie została policzona albo dotyczy innego modelu g niż obecnie przypisany do datasetu
- **THEN** sekcja granicy podaje komendę `uv run bif-reproduce --oracle` zamiast wartości, a reszta raportu jest bez zmian
