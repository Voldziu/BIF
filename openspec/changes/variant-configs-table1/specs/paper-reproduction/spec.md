# Spec Delta

## ADDED Requirements

### Requirement: Podział walidacyjny
Przebieg komórki syntetycznej z włączonym podziałem walidacyjnym SHALL trenować przełączniki na części zbioru treningowego i liczyć metrykę na pozostałej części zbioru treningowego. Zbiór testowy MUST NOT brać udziału w takim przebiegu. Przebieg bez tej flagi MUST używać dokładnie tych samych zbiorów treningowego i testowego co dotąd.

#### Scenario: Walidacja wydzielona z treningu
- **WHEN** przebieg xor inst-pe ma włączony podział walidacyjny
- **THEN** przełączniki uczą się na 6400 przykładach, MCC jest liczone na 1600 pozostałych przykładach treningowych, a żaden przykład testowy nie jest użyty

#### Scenario: Zbiór testowy bez zmian
- **WHEN** przebieg bez podziału walidacyjnego jest liczony po tej zmianie z tymi samymi hiperparametrami, seedem i liczbą wątków co zapisany przebieg
- **THEN** wartość metryki jest identyczna z zapisaną

### Requirement: Strojenie wariantów lokalnych na walidacji
Na żądanie (`--tune-val`) komenda `bif-reproduce` SHALL stroić każdą komórkę inst-samp i inst-pe Tab. 1 osobną siatką wariantu, bez KL, z wyborem na podziale walidacyjnym. Zwycięzca to konfiguracja o najwyższym średnim MCC z seedów 0 i 1. Konfiguracja nieudana na którymś z tych seedów MUST przegrywać z każdą udaną. Zwycięska konfiguracja MUST zostać policzona bez podziału walidacyjnego na seedach 0–4 ze źródłem hiperparametrów `val`.

#### Scenario: Osobne siatki wariantów
- **WHEN** użytkownik uruchamia `uv run bif-reproduce --tune-val --cells t1/syn4`
- **THEN** inst-samp jest strojony po lr {0.1, 0.01} × epochs {5, 10, 20, 50} × num_Dir_samples {20, 50, 100} przy batch 110, a inst-pe po lr {0.01, 0.05, 0.1} × epochs {3, 5, 10, 20, 50} × batch {10, 50, 110, 200}, oba z `kl_term=0`

#### Scenario: Wynik na zbiorze testowym
- **WHEN** strojenie komórki xor inst-pe wybrało konfigurację
- **THEN** plik wyników zawiera jej przebiegi dla seedów 0–4 liczone na zbiorze testowym, ze źródłem `val`, a przebiegi wyboru na walidacji są zapisane osobno i nie trafiają do Tab. 1

#### Scenario: Inne źródła bez zmian
- **WHEN** użytkownik uruchamia `--tune-val`
- **THEN** wyniki bazowe i wyniki strojenia na zbiorze testowym (`--tune`) w pliku wyników i w raporcie pozostają bez zmian

### Requirement: Sampling bez KL
Przebieg z samplingiem bez KL SHALL zakończyć się wynikiem, gdy parametry Dirichleta niektórych cech spadną do 0, zamiast przerwać się błędem rozkładu Gamma. Gdy przełączniki instancji przestaną być skończone, przebieg MUST zostać zapisany jako nieudany. Przebiegi, w których parametry Dirichleta pozostają dodatnie, MUST dawać bit w bit te same wartości co przed zmianą.

#### Scenario: Parametr Dirichleta równy zero
- **WHEN** w przebiegu Syn4 inst-samp bez KL parametr Dirichleta jednej cechy spada do 0
- **THEN** przebieg trwa dalej i kończy się wynikiem albo rekordem nieudanym, a seria liczy kolejne przebiegi

#### Scenario: Zapisane wyniki bez zmian
- **WHEN** zapisany przebieg samplingu z KL jest liczony ponownie po tej zmianie
- **THEN** wartość metryki jest identyczna z zapisaną

### Requirement: Wskaźnik wycieku etykiety
Rekord każdego przebiegu lokalnej komórki Tab. 1 SHALL zawierać `leak` i `leak_truth`. `leak` to suma po cechach modułów różnicy częstości wyboru cechy między klasami. Wybór to k cech o największej ważności, gdzie k to liczba prawdziwych cech instancji. `leak_truth` to ta sama wielkość dla prawdziwych cech. Pola MUST NOT zmieniać wartości metryki ani klucza wznowienia.

#### Scenario: Wyciek na Syn2
- **WHEN** w przebiegu orange_skin inst-samp klasa 0 wybiera cechy istotne, a klasa 1 cechy nieistotne
- **THEN** rekord ma `leak` wyraźnie większe od 0 i `leak_truth` równe 0, bo prawdziwe cechy Syn2 są takie same w obu klasach

#### Scenario: Wyjaśnienie zgodne z prawdą
- **WHEN** przełączniki każdej instancji wybierają dokładnie jej prawdziwe cechy
- **THEN** `leak` jest równe `leak_truth`

### Requirement: Wyniki strojenia na walidacji w raporcie
Raport SHALL pokazywać w Tab. 1 dla komórek inst-samp i inst-pe wynik źródła `val` w osobnym wierszu pod wierszem bazowym i wierszem strojenia na zbiorze testowym: średnią ± std, status według tego samego kryterium zgodności i wybraną konfigurację. Dla komórek lokalnych raport MUST pokazywać średnie `leak` i `leak_truth`. Bilans MUST mieć osobną linię dla źródła `val`.

#### Scenario: Komórka po strojeniu na walidacji
- **WHEN** komórka syn4 inst-pe ma przebiegi źródła `val` dla seedów 0–4
- **THEN** raport ma wiersz bazowy i wiersz `val` z jego statusem i konfiguracją, a oba pokazują średni wyciek

#### Scenario: Brak przebiegów val
- **WHEN** strojenia na walidacji jeszcze nie uruchomiono
- **THEN** wiersz `val` ma status BRAK, a pozostałe wiersze i statusy są takie jak przed zmianą
