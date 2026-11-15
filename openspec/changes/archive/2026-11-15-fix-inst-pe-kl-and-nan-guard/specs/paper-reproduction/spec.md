# Spec Delta

## MODIFIED Requirements

### Requirement: Bazowe hiperparametry
Każda komórka SHALL domyślnie używać hiperparametrów datasetu z `params.yml` (lr, epochs, batch, alpha, num_Dir_samples). Od `params.yml` MUST różnić się wyłącznie przełącznikami wariantu (`switch_nn`, `point_estimate`, `kl_term`). Wariant inst-pe MUST używać `kl_term=0` (point estimate bez KL, Appendix B.1) niezależnie od `kl_term` w `params.yml`. Komórki MNIST używają domyślnych hiperparametrów `bif-mnist`.

#### Scenario: Wariant spoza params.yml
- **WHEN** uruchamiana jest komórka xor inst-pe, a `params.yml` definiuje dla xor wariant inst-samp
- **THEN** przebieg używa lr, epochs, batch, alpha i num_Dir_samples z wpisu xor oraz `switch_nn=1`, `point_estimate=1` i `kl_term=0`

#### Scenario: inst-pe bez KL mimo KL w params.yml
- **WHEN** uruchamiana jest komórka nonlinear_additive inst-pe, a wpis nonlinear_additive w `params.yml` ma `kl_term: 1`
- **THEN** przebieg używa `kl_term=0`

### Requirement: Zapis i wznawianie
Każdy zakończony przebieg (komórka, konfiguracja hiperparametrów, seed) SHALL zostać dopisany do pliku wyników w `outputs/reproduction/`. Plik MUST zawierać metrykę, pełne hiperparametry i znacznik czasu. Przebieg zakończony błędem nieskończonych przełączników MUST zostać zapisany jako nieudany: bez wartości metryki i z powodem. Ponowne uruchomienie MUST pominąć przebiegi już obecne w pliku, także nieudane, chyba że użytkownik poda `--force`. Przebieg zakończony innym błędem MUST NOT być zapisany.

#### Scenario: Wznowienie po przerwaniu
- **WHEN** seria została przerwana po 3 z 5 seedów komórki, a użytkownik uruchamia tę samą komendę ponownie
- **THEN** liczone są tylko brakujące seedy, a raport uwzględnia wszystkie 5

#### Scenario: Nieudany przebieg nie jest powtarzany
- **WHEN** przebieg komórki dla seeda 2 zakończył się błędem nieskończonych przełączników, a użytkownik uruchamia tę samą komendę ponownie bez `--force`
- **THEN** plik wyników zawiera rekord nieudany dla seeda 2 bez wartości metryki, a przebieg nie jest liczony ponownie

#### Scenario: Inny błąd
- **WHEN** przebieg kończy się błędem innym niż nieskończone przełączniki (np. brak pliku danych)
- **THEN** przebieg jest zgłaszany jako błąd komendy, nie ma rekordu w pliku wyników i jest liczony przy kolejnym uruchomieniu

### Requirement: Kryterium zgodności
Status komórki SHALL wynikać z tolerancji = max(2·σ papera, próg), gdzie próg to 0.02 dla MCC, 0.01 (1 pp) dla accuracy tabelarycznego i 0.01 dla accuracy MNIST:
- ZGODNE, gdy |średnia − paper| ≤ tolerancja;
- LEPSZE, gdy średnia > paper + tolerancja;
- ROZNICA, gdy średnia < paper − tolerancja;
- NIEUDANE, gdy choć jeden seed serii ma przebieg nieudany (nieskończone przełączniki); ten status ma pierwszeństwo przed pozostałymi.

#### Scenario: Sigma zero
- **WHEN** paper podaje dla Syn1 inst-samp wartość 1.0 i σ = 0, a nasza średnia wynosi 0.985
- **THEN** tolerancja wynosi 0.02, a status to ZGODNE

#### Scenario: Wynik poniżej papera
- **WHEN** paper podaje dla Syn1 inst-samp wartość 1.0 i σ = 0, a nasza średnia wynosi 0.70
- **THEN** status to ROZNICA

#### Scenario: Nieudany seed
- **WHEN** 4 z 5 seedów komórki ma wartość metryki, a seed 3 ma przebieg nieudany
- **THEN** status to NIEUDANE niezależnie od średniej z 4 udanych seedów

### Requirement: Strojenie odstających komórek
Na żądanie (`--tune`) komenda SHALL stroić tylko komórki tabelaryczne ze statusem ROZNICA albo NIEUDANE. Strojenie to stała siatka lr × alpha × epochs (najwyżej 20 konfiguracji) liczona na seedzie 0. Konfiguracja nieudana na seedzie 0 MUST być traktowana jako gorsza od każdej udanej i MUST NOT blokować wyboru najlepszej. Najlepsza konfiguracja MUST zostać policzona na pełnej serii seedów. W raporcie komórka MUST mieć źródło hiperparametrów „po strojeniu” i ich wartości, a wynik bazowy MUST pozostać widoczny.

#### Scenario: Strojenie komórki
- **WHEN** komórka xor inst-samp ma status ROZNICA, a użytkownik uruchamia `uv run bif-reproduce --tune`
- **THEN** raport pokazuje wynik bazowy i wynik po strojeniu z użytymi hiperparametrami

#### Scenario: Komórki nie stroimy
- **WHEN** komórka ma status ZGODNE albo LEPSZE
- **THEN** `--tune` jej nie stroi

#### Scenario: Nieudana konfiguracja siatki
- **WHEN** w siatce komórki dwie konfiguracje są nieudane na seedzie 0, a pozostałe mają wartości metryki
- **THEN** najlepsza konfiguracja jest wybierana spośród udanych i liczona na pełnej serii seedów

#### Scenario: Cała siatka nieudana
- **WHEN** wszystkie konfiguracje siatki komórki są nieudane na seedzie 0
- **THEN** komórka nie dostaje wyniku po strojeniu, a komenda loguje ostrzeżenie

### Requirement: Raport porównawczy
Komenda `bif-reproduce --report` SHALL wygenerować z pliku wyników raport markdown `docs/reproduction/bif-paper-results.md` w układzie tabel papera. Każda komórka MUST zawierać: średnią ± std, wartość papera ± σ, status, liczbę seedów i źródło hiperparametrów. Komórki bez wyników MUST mieć status BRAK. Komórka z nieudanymi przebiegami MUST podawać liczbę nieudanych seedów, a średnia i std MUST być liczone tylko z udanych.

#### Scenario: Raport częściowy
- **WHEN** policzono tylko Tab. 1, a użytkownik generuje raport
- **THEN** raport zawiera Tab. 1 ze statusami, a komórki Tab. 2 i Tab. 4 mają status BRAK

#### Scenario: Komórka z nieudanymi seedami
- **WHEN** komórka ma 3 udane seedy i 2 nieudane
- **THEN** wiersz raportu pokazuje średnią ± std z 3 seedów, informację o 2 nieudanych seedach i status NIEUDANE
