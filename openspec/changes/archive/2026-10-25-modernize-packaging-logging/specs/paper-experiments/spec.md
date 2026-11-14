# Spec Delta

## Purpose

Opisuje eksperymenty z papera BIF (arXiv:2010.13872), które repozytorium odtwarza: datasety, metryki, tryby globalny/lokalny i skrypty metod porównawczych. To punkt wyjścia do rozszerzeń w pracy magisterskiej.

## ADDED Requirements

### Requirement: Datasety syntetyczne
Komenda `bif` SHALL obsługiwać datasety syntetyczne xor, subtract, orange_skin, nonlinear_additive, syn4, syn5, syn6, generowane w locie z ustalonym seedem numpy, i raportować MCC zgodności wybranych cech z cechami prawdziwymi.

#### Scenario: Dataset syntetyczny
- **WHEN** użytkownik uruchamia `uv run bif --dataset orange_skin`
- **THEN** przebieg generuje dane, trenuje przełączniki BIF na pretrenowanym modelu g z `data/checkpoints/` i loguje MCC

### Requirement: Datasety rzeczywiste
Komenda `bif` SHALL obsługiwać datasety credit, adult_short i intrusion i raportować dokładność klasyfikacji na `k` najważniejszych cechach (`--ktop_real`). Adult jest w repozytorium; credit i intrusion użytkownik umieszcza w `data/` (intrusion jest pobierany automatycznie, jeśli brak).

#### Scenario: Dataset rzeczywisty
- **WHEN** użytkownik uruchamia `uv run bif --dataset adult_short`
- **THEN** przebieg loguje dokładność klasyfikacji dla wybranych najważniejszych cech

### Requirement: Wyjaśnienia globalne i lokalne
BIF SHALL uczyć rozkładu Dirichleta nad ważnością cech albo globalnie (jeden wektor ważności, `--switch_nn 0`), albo lokalnie (sieć ważności per instancja, `--switch_nn 1`), na zamrożonym modelu g.

#### Scenario: Tryb lokalny
- **WHEN** przebieg używa `--switch_nn 1` (np. xor z `params.yml`)
- **THEN** ważności są wyznaczane dla każdej instancji testowej osobno

### Requirement: Pretrenowane i własne modele g
Pretrenowane modele g dla datasetów syntetycznych i rzeczywistych SHALL być dostarczone w `data/checkpoints/`; użytkownik MUST móc wytrenować własny przez `--train_model 1` lub `bif-train --mode train`.

#### Scenario: Własny model
- **WHEN** użytkownik uruchamia `uv run bif-train --dataset xor --mode train --train_epochs 500`
- **THEN** powstaje nowy checkpoint modelu g dla xor

### Requirement: MNIST
Repozytorium SHALL odtwarzać eksperyment MNIST (cyfry 3 vs 8, wybór łatek): `bif-mnist-posthoc` trenuje klasyfikator oceny post hoc, `bif-mnist` uruchamia BIF i loguje dokładności dla k = 1..5. MNIST MUST być pobierany do `data/MNIST/` przy pierwszym użyciu; pretrenowany klasyfikator 3 vs 8 jest w repozytorium.

#### Scenario: BIF na MNIST
- **WHEN** użytkownik uruchamia `uv run bif-mnist`
- **THEN** przebieg loguje `accuracies: [...]` dla k = 1..5

### Requirement: Metody porównawcze i trade-offy
Skrypty metod porównawczych (L2X, INVASE, LIME, SHAP) dla Tabeli 1, Tabeli 3 i eksperymentów trade-off fairness (Rys. 3) i privacy (Rys. 4) SHALL znajdować się w `experiments/` i importować kod BIF jako pakiet `bif`. Nie są one częścią pakietu i nie podlegają bramkom jakości.

#### Scenario: Lokalizacja benchmarków
- **WHEN** użytkownik szuka skryptu INVASE dla danych syntetycznych
- **THEN** znajduje go w `experiments/comparison_methods/INVASE/` (opis w README)
