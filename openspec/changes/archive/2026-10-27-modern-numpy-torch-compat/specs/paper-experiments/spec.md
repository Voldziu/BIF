# Spec Delta

## ADDED Requirements

### Requirement: Współczesny stos numeryczny
Eksperymenty z papera SHALL działać na zablokowanych w `uv.lock` wersjach numpy 2.x i torch 2.x. Lokalne wyjaśnienia dla syn4, syn5 i syn6 MUST działać mimo różnej liczby cech istotnych na próbkę (syn4/syn5: 2 lub 4), z zachowaniem dotychczasowego wyniku dla danych jednorodnych (syn6).

#### Scenario: syn4 lokalnie
- **WHEN** użytkownik uruchamia `uv run bif --dataset syn4 --switch_nn 1`
- **THEN** przebieg kończy się bez błędu i loguje MCC

#### Scenario: syn6 lokalnie
- **WHEN** użytkownik uruchamia `uv run bif --dataset syn6 --switch_nn 1`
- **THEN** przebieg kończy się bez błędu i loguje MCC, a cechy prawdziwe są porównywane jako zwykła tablica liczbowa

### Requirement: Działanie bez GPU
Komendy `bif` i `bif-mnist` SHALL działać na maszynie bez CUDA, w tym z dostarczonym pretrenowanym klasyfikatorem MNIST zapisanym na GPU.

#### Scenario: MNIST na CPU
- **WHEN** użytkownik uruchamia `uv run bif-mnist --no-cuda` na maszynie bez GPU
- **THEN** klasyfikator 3 vs 8 wczytuje się, a przebieg loguje `accuracies: [...]`
