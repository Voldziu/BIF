# Spec Delta

## ADDED Requirements

### Requirement: Testy serii przebiegów
Zestaw testów SHALL sprawdzać, że przebieg z seedem zapisuje checkpoint z sufiksem seeda i wiersz CSV zakończony seedem oraz że `--runs_num 2 --seed 0` daje dwa przebiegi (pierwszy z referencyjnym MCC), linię podsumowania i pliki dla obu seedów.

#### Scenario: Testy serii
- **WHEN** uruchomiono `uv run pytest`
- **THEN** testy seeda w nazwach plików/CSV i pętli `--runs_num` przechodzą
