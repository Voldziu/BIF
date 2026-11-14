# Spec Delta

## MODIFIED Requirements

### Requirement: Datasety rzeczywiste
Komenda `bif` SHALL obsługiwać datasety credit, adult_short i intrusion i raportować dokładność klasyfikacji na `k` najważniejszych cechach (`--ktop_real`). Adult jest w repozytorium; credit i intrusion użytkownik umieszcza w `data/` (intrusion jest pobierany automatycznie, jeśli brak). README MUST opisywać przygotowanie credit z OpenML (dataset 1597, format parquet) do `data/Kaggle_Credit/creditcard.csv` z kolumną `Class` jako liczbą całkowitą, jako alternatywę dla linków Dropbox.

#### Scenario: Dataset rzeczywisty
- **WHEN** użytkownik uruchamia `uv run bif --dataset adult_short`
- **THEN** przebieg loguje dokładność klasyfikacji dla wybranych najważniejszych cech

#### Scenario: Credit z OpenML
- **WHEN** użytkownik skonwertował plik parquet OpenML 1597 według README do `data/Kaggle_Credit/creditcard.csv`
- **THEN** `uv run bif --dataset credit` wczytuje 284807 transakcji (492 pozytywne) i loguje dokładność dla wybranych najważniejszych cech
