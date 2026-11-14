# Spec Delta

## ADDED Requirements

### Requirement: Testy regresji zgodności
Zestaw testów SHALL zawierać lekkie przebiegi lokalne dla syn4 (dane nierówne) i syn6 (dane jednorodne), test budowy tablicy cech prawdziwych oraz przebieg `bif-mnist` na CPU, pomijany, gdy dane MNIST nie zostały pobrane.

#### Scenario: Testy zgodności
- **WHEN** uruchomiono `uv run pytest` z pobranym MNIST
- **THEN** testy syn4, syn6, tablic nierównych i MNIST na CPU przechodzą

#### Scenario: Brak danych MNIST
- **WHEN** uruchomiono `uv run pytest` bez `data/MNIST/raw`
- **THEN** test MNIST jest pominięty, a pozostałe przechodzą
