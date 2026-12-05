# paper-experiments Specification

## Purpose
Opisuje eksperymenty z papera BIF (arXiv:2010.13872), które repozytorium odtwarza: datasety, metryki, tryby globalny/lokalny i skrypty metod porównawczych. To punkt wyjścia do rozszerzeń w pracy magisterskiej.

## Requirements

### Requirement: Datasety syntetyczne
Komenda `bif` SHALL obsługiwać datasety syntetyczne xor, subtract, orange_skin, nonlinear_additive, syn4, syn5, syn6, generowane w locie z ustalonym seedem numpy, i raportować MCC zgodności wybranych cech z cechami prawdziwymi.

#### Scenario: Dataset syntetyczny
- **WHEN** użytkownik uruchamia `uv run bif --dataset orange_skin`
- **THEN** przebieg generuje dane, trenuje przełączniki BIF na pretrenowanym modelu g z `data/checkpoints/` i loguje MCC

### Requirement: Datasety rzeczywiste
Komenda `bif` SHALL obsługiwać datasety credit, adult_short i intrusion i raportować dokładność klasyfikacji na `k` najważniejszych cechach (`--ktop_real`). Adult jest w repozytorium; credit i intrusion użytkownik umieszcza w `data/` (intrusion jest pobierany automatycznie, jeśli brak). README MUST opisywać przygotowanie credit z OpenML (dataset 1597, format parquet) do `data/Kaggle_Credit/creditcard.csv` z kolumną `Class` jako liczbą całkowitą, jako alternatywę dla linków Dropbox.

#### Scenario: Dataset rzeczywisty
- **WHEN** użytkownik uruchamia `uv run bif --dataset adult_short`
- **THEN** przebieg loguje dokładność klasyfikacji dla wybranych najważniejszych cech

#### Scenario: Credit z OpenML
- **WHEN** użytkownik skonwertował plik parquet OpenML 1597 według README do `data/Kaggle_Credit/creditcard.csv`
- **THEN** `uv run bif --dataset credit` wczytuje 284807 transakcji (492 pozytywne) i loguje dokładność dla wybranych najważniejszych cech
### Requirement: Wyjaśnienia globalne i lokalne
BIF SHALL uczyć rozkładu Dirichleta nad ważnością cech albo globalnie (jeden wektor ważności, `--switch_nn 0`), albo lokalnie (sieć ważności per instancja, `--switch_nn 1`), na zamrożonym modelu g.

#### Scenario: Tryb lokalny
- **WHEN** przebieg używa `--switch_nn 1` (np. xor z `params.yml`)
- **THEN** ważności są wyznaczane dla każdej instancji testowej osobno

### Requirement: Pretrenowane i własne modele g
Pretrenowane modele g dla datasetów syntetycznych i rzeczywistych SHALL być dostarczone w `data/checkpoints/`; użytkownik MUST móc wytrenować własny przez `--train_model 1` lub `bif-train --mode train`. Każdy dataset z dostarczonym modelem MUST mieć przypisany dokładnie jeden plik, niezależnie od kolejności plików w katalogu; dla orange_skin jest to `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`. Przypisany model MUST osiągać na wygenerowanym zbiorze testowym datasetu syntetycznego accuracy zgodne z nazwą pliku (±0.05).

#### Scenario: Własny model
- **WHEN** użytkownik uruchamia `uv run bif-train --dataset xor --mode train --train_epochs 500`
- **THEN** powstaje nowy checkpoint modelu g dla xor

#### Scenario: Model g dla orange_skin
- **WHEN** użytkownik uruchamia `uv run bif --dataset orange_skin`
- **THEN** przebieg ładuje `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`, a nie `..._acc_1.00.npy` (trenowany na `orange_skin_mean5`)

#### Scenario: Model pasuje do danych
- **WHEN** dla xor, orange_skin, nonlinear_additive, syn4, syn5 i syn6 przypisany model g ocenia wygenerowany zbiór testowy
- **THEN** accuracy różni się od wartości w nazwie pliku najwyżej o 0.05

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

### Requirement: Nieskończone przełączniki
Komenda `bif` SHALL sprawdzać, czy przełączniki S (wektor globalny albo ważności lokalne dla zbioru testowego) są skończone, zanim policzy MCC lub accuracy. Gdy S zawiera NaN albo ±inf, przebieg MUST zakończyć się jawnym błędem z nazwą datasetu i liczbą nieskończonych wartości. Nie wolno wtedy logować ani zapisywać metryki. Dla skończonego S wynik MUST być taki sam jak bez sprawdzenia.

#### Scenario: NaN w przełącznikach lokalnych
- **WHEN** trening sieci ważności doprowadził do NaN w wagach, więc S dla zbioru testowego zawiera NaN
- **THEN** `bif` kończy się błędem nieskończonych przełączników, nie loguje MCC i nie dopisuje wiersza do pliku wyników CSV

#### Scenario: Skończone przełączniki
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --seed 0`
- **THEN** MCC jest równe wartości referencyjnej dla tego środowiska z `tests/reference_values.json`
