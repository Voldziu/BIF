# paper-reproduction Specification

## Purpose
Powtarzalne odtwarzanie wierszy BIF z rozdz. 5 papera arXiv:2010.13872v2 na wielu seedach i porównanie ich z liczbami z papera według jawnego kryterium zgodności, z raportem w repozytorium.

## Requirements

### Requirement: Macierz komórek z papera
Komenda `bif-reproduce` SHALL znać wszystkie komórki BIF z rozdz. 5 papera, poza intrusion i Diabetes. Komórki to:
- Tab. 1: Syn1–3 (xor, orange_skin, nonlinear_additive) w wariantach global, inst-samp i inst-pe; Syn4–6 w wariantach inst-samp i inst-pe;
- Tab. 2: adult i credit, tryby local i global, k = 1, 3, 5;
- Tab. 4: MNIST 3 vs 8, k = 1..5.

#### Scenario: Lista komórek
- **WHEN** użytkownik uruchamia `uv run bif-reproduce --list`
- **THEN** komenda wypisuje każdą komórkę z identyfikatorem, tabelą papera, datasetem, wariantem i k, bez uruchamiania obliczeń

#### Scenario: Wariant global dla Syn4–6
- **WHEN** macierz jest budowana
- **THEN** nie zawiera komórek global dla syn4, syn5 i syn6 (w paperze „-”)

### Requirement: Warianty adult i credit
Komórki local dla adult i credit SHALL występować w dwóch wariantach: `params` (hiperparametry i tryb z `params.yml`, czyli sampling z KL) oraz `paper-b1` (point estimate bez KL, zgodnie z Appendix B.1). Komórki global dla adult i credit MUST używać point estimate bez KL.

#### Scenario: Dwa warianty local
- **WHEN** użytkownik uruchamia komórki Tab. 2 dla adult w trybie local
- **THEN** raport pokazuje osobne wiersze dla wariantu `params` i `paper-b1`, oba porównane z tą samą wartością z papera

### Requirement: Bazowe hiperparametry
Każda komórka SHALL domyślnie używać hiperparametrów datasetu z `params.yml` (lr, epochs, batch, alpha, num_Dir_samples). Od `params.yml` MUST różnić się wyłącznie przełącznikami wariantu (`switch_nn`, `point_estimate`, `kl_term`). Wariant inst-pe MUST używać `kl_term=0` (point estimate bez KL, Appendix B.1) niezależnie od `kl_term` w `params.yml`. Komórki MNIST używają domyślnych hiperparametrów `bif-mnist`.

#### Scenario: Wariant spoza params.yml
- **WHEN** uruchamiana jest komórka xor inst-pe, a `params.yml` definiuje dla xor wariant inst-samp
- **THEN** przebieg używa lr, epochs, batch, alpha i num_Dir_samples z wpisu xor oraz `switch_nn=1`, `point_estimate=1` i `kl_term=0`

#### Scenario: inst-pe bez KL mimo KL w params.yml
- **WHEN** uruchamiana jest komórka nonlinear_additive inst-pe, a wpis nonlinear_additive w `params.yml` ma `kl_term: 1`
- **THEN** przebieg używa `kl_term=0`

### Requirement: Seria seedów
Każda komórka SHALL być liczona na 5 seedach 0..4. Dla każdej komórki MUST zostać obliczone średnia i odchylenie standardowe (ddof=1). Liczba seedów MUST być konfigurowalna z linii poleceń.

#### Scenario: Domyślna seria
- **WHEN** użytkownik uruchamia `uv run bif-reproduce --cells table1`
- **THEN** każda komórka Tab. 1 ma wyniki dla seedów 0, 1, 2, 3, 4 oraz średnią i std

### Requirement: Jeden trening na wiele k
Dla komórek Tab. 2 i Tab. 4 przełączniki BIF SHALL być trenowane raz na (dataset, tryb, wariant, seed). Wszystkie wartości k MUST być ewaluowane na tych samych przełącznikach. Wynik dla danego k MUST być identyczny z wynikiem pojedynczego przebiegu `bif` z tym k, tym seedem i tą samą liczbą wątków torch.

#### Scenario: Zgodność z bif
- **WHEN** komórka credit local `params` dla seeda 0 i k = 3 jest liczona przez `bif-reproduce` z `--threads-per-job T`
- **THEN** accuracy jest równe wynikowi `uv run bif --dataset credit --seed 0 --ktop_real 3` uruchomionego z T wątkami torch (np. `OMP_NUM_THREADS=T`)

### Requirement: Zapis i wznawianie
Każdy zakończony przebieg (komórka, konfiguracja hiperparametrów, seed) SHALL zostać dopisany do pliku wyników w `outputs/reproduction/`. Plik MUST zawierać metrykę, pełne hiperparametry, nazwę pliku modelu g i znacznik czasu. Przebieg zakończony błędem nieskończonych przełączników MUST zostać zapisany jako nieudany: bez wartości metryki i z powodem. Ponowne uruchomienie MUST pominąć przebiegi już obecne w pliku, także nieudane, chyba że użytkownik poda `--force`. Rekord liczony na innym modelu g niż obecnie przypisany do datasetu MUST być traktowany jako nieaktualny: nie jest przebiegiem obecnym w pliku i nie trafia do raportu. Przebieg zakończony innym błędem MUST NOT być zapisany.

#### Scenario: Wznowienie po przerwaniu
- **WHEN** seria została przerwana po 3 z 5 seedów komórki, a użytkownik uruchamia tę samą komendę ponownie
- **THEN** liczone są tylko brakujące seedy, a raport uwzględnia wszystkie 5

#### Scenario: Nieudany przebieg nie jest powtarzany
- **WHEN** przebieg komórki dla seeda 2 zakończył się błędem nieskończonych przełączników, a użytkownik uruchamia tę samą komendę ponownie bez `--force`
- **THEN** plik wyników zawiera rekord nieudany dla seeda 2 bez wartości metryki, a przebieg nie jest liczony ponownie

#### Scenario: Inny błąd
- **WHEN** przebieg kończy się błędem innym niż nieskończone przełączniki (np. brak pliku danych)
- **THEN** przebieg jest zgłaszany jako błąd komendy, nie ma rekordu w pliku wyników i jest liczony przy kolejnym uruchomieniu

#### Scenario: Zmiana modelu g
- **WHEN** plik wyników zawiera komplet przebiegów komórki orange_skin inst-pe policzonych na `orange_skin_nn_LR_model0_epochs_500_acc_1.00.npy`, a dataset ma teraz przypisany `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`
- **THEN** `bif-reproduce` bez `--force` liczy wszystkie seedy tej komórki ponownie, a raport pokazuje tylko nowe wyniki

#### Scenario: Rekord sprzed zapisu modelu g
- **WHEN** rekord nie zawiera nazwy pliku modelu g
- **THEN** przyjmuje się model g przypisany datasetowi przed wprowadzeniem tego pola (dla orange_skin `..._acc_1.00.npy`, dla pozostałych datasetów ten sam plik co obecnie)

### Requirement: Równoległe uruchamianie
Komenda `bif-reproduce` SHALL przyjmować `--jobs N` i wykonywać niezależne przebiegi równolegle w N procesach na CPU. Liczba wątków torch na przebieg (`--threads-per-job`) MUST być taka sama w każdym trybie i zapisana przy wyniku. Wartość metryki każdego przebiegu MUST być identyczna z wynikiem przy `--jobs 1`. Przebiegi, które zapisują ten sam checkpoint przełączników, MUST NOT biec jednocześnie. Plik wyników zapisuje wyłącznie proces główny.

#### Scenario: Wynik niezależny od liczby procesów
- **WHEN** ten sam zestaw komórek i seedów jest liczony z `--jobs 1` i z `--jobs 4`
- **THEN** wartości metryk w pliku wyników są identyczne dla każdej pary (komórka, seed)

#### Scenario: Warianty dzielące checkpoint
- **WHEN** komórki xor inst-samp i xor inst-pe dla seeda 0 są w kolejce przy `--jobs 4`
- **THEN** są wykonywane po kolei w tym samym procesie, a każda ma wynik równy przebiegowi sekwencyjnemu

### Requirement: Wartości referencyjne papera
Wartości z papera (średnie i σ z Tab. 1–5) SHALL być przechowywane jako dane w pakiecie, z odnośnikiem do tabeli i komórki papera. Brak σ w paperze MUST być zapisany jawnie, a nie jako 0.

#### Scenario: Referencja komórki
- **WHEN** raport porównuje komórkę Syn3 inst-samp
- **THEN** używa wartości 0.936 i σ = 0.107 z Tab. 1 i Tab. 3 papera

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

### Requirement: Rozkład wag globalnych (informacyjnie)
Dla komórek global Syn1–3 raport SHALL podawać średnią i odchylenie standardowe rozkładu Dirichleta wag ważności oraz sumę odchyleń, uśrednione po seedach. Raport zestawia je z Rys. 2 i Appendix C papera (Syn1 ≈ [0.50, 0.50], Syn2 ≈ 0.25 na każdą z 4 cech; Σσ: Syn2 = 0.25, Syn3 = 0.49). Tych wartości nie obejmuje kryterium zgodności.

#### Scenario: Niepewność Syn2 vs Syn3
- **WHEN** policzono komórki global dla orange_skin i nonlinear_additive
- **THEN** raport podaje Σσ dla obu, wartości z papera i informację, czy Σσ dla Syn3 jest większe niż dla Syn2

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
