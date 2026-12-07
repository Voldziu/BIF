# importance-network-experiments Specification

## Purpose

Opisuje eksperymenty nad architekturą sieci ważności wykraczające poza paper BIF: jakie sieci są porównywane, jak mierzy się ich koszt i jakość, w jakich stałych warunkach i gdzie trafia raport.

## Requirements

### Requirement: Wybór sieci ważności w bif-mnist
Komenda `bif-mnist` SHALL przyjmować opcję `--importance-network <nazwa>` wybierającą architekturę sieci ważności. Wartość domyślna MUST być architekturą z papera, a przebieg bez tej opcji MUST dawać wyniki identyczne z dotychczasowymi. Nieznana nazwa MUST kończyć przebieg błędem z listą dostępnych nazw.

#### Scenario: Domyślna architektura
- **WHEN** użytkownik uruchamia `bif-mnist` z seedem 0 bez opcji `--importance-network`
- **THEN** accuracy dla k = 1..5 są identyczne z wartościami komórki Tab. 4 dla seeda 0 sprzed zmiany

#### Scenario: Nieznana nazwa
- **WHEN** użytkownik podaje `--importance-network nie-ma-takiej`
- **THEN** przebieg kończy się błędem wymieniającym dostępne nazwy i nie uczy żadnego modelu

### Requirement: Kandydaci eksperymentu architektury
Eksperyment architektury SHALL porównywać 13 kandydatów: `mlp-paper`, `mlp-300`, `mlp-100`, `mlp-30`, `mlp-10`, `mlp-3`, `cnn-wide`, `cnn-neigh`, `cnn-local`, ich warianty `-half` z połową kanałów oraz `global`. Każdy kandydat MUST zwracać jeden wynik ważności na łatkę 4x4 (49 łatek na obraz).

#### Scenario: Lista kandydatów
- **WHEN** użytkownik uruchamia `bif-importance-network --list`
- **THEN** komenda wypisuje 13 kandydatów z liczbą parametrów i mnożeń-dodawań i nie uruchamia żadnego uczenia

#### Scenario: Pole recepcyjne sieci lokalnej
- **WHEN** w obrazie zmienia się piksel spoza danej łatki
- **THEN** wynik tej łatki zwrócony przez `cnn-local` się nie zmienia

### Requirement: Koszt kandydata
Dla każdego kandydata SHALL być podawana liczba uczonych parametrów oraz liczba mnożeń-dodawań na jedno wyjaśnienie (jedno przejście jednego obrazu przez sieć ważności). Obie liczby MUST wynikać wyłącznie z architektury i MUST NOT zależeć od maszyny ani seeda. Czas uczenia sieci ważności MUST być zapisywany przy wyniku jako miara pomocnicza.

#### Scenario: Koszt obecnej sieci
- **WHEN** liczony jest koszt `mlp-paper`
- **THEN** wynik to 341 749 parametrów i 339 900 mnożeń-dodawań

#### Scenario: Koszt sieci konwolucyjnej
- **WHEN** liczony jest koszt `cnn-neigh`
- **THEN** wynik to 2 161 parametrów i 157 584 mnożeń-dodawań

### Requirement: Stałe warunki porównania
Kandydaci SHALL różnić się wyłącznie siecią ważności i jej learning rate. Zadanie (cyfry 3 vs 8), łatki 4x4, klasyfikator oceny post hoc, point estimate bez KL, liczba epok i rozmiar batcha MUST być takie jak w domyślnym `bif-mnist`. Dla danego seeda i podziału danych wszyscy kandydaci MUST być liczeni na modelu g o identycznych wagach.

#### Scenario: Ten sam model g
- **WHEN** dwóch różnych kandydatów jest liczonych dla seeda 0 na pełnej części treningowej
- **THEN** wagi modelu g w obu przebiegach są identyczne

### Requirement: Strojenie learning rate na walidacji
Learning rate każdego kandydata SHALL być wybierany z siatki 1e-3, 3e-3, 1e-2 na podziale walidacyjnym wydzielonym z części treningowej, na seedach 0 i 1, według średniego accuracy post hoc po seedach i k = 1..5. Wybrana wartość MUST zostać policzona na pełnej części treningowej i zbiorze testowym na 5 seedach 0..4. Zbiór testowy MUST NOT brać udziału w wyborze.

#### Scenario: Wybór i przebieg końcowy
- **WHEN** dla kandydata najwyższą średnią na walidacji daje learning rate 1e-2
- **THEN** wyniki kandydata w raporcie pochodzą z przebiegów z learning rate 1e-2 na zbiorze testowym, seedy 0..4

#### Scenario: Remis
- **WHEN** dwie wartości learning rate dają tę samą średnią na walidacji
- **THEN** wybierana jest mniejsza

### Requirement: Wiersz papera
Eksperyment SHALL zawierać wiersz papera: `mlp-paper` z domyślnymi hiperparametrami `bif-mnist`, bez strojenia. Jego wartości dla każdego seeda i k MUST być identyczne z wartościami komórki Tab. 4 w `bif-reproduce` przy tej samej liczbie wątków. Wiersz papera MUST NOT być kandydatem do wyboru zwycięzcy.

#### Scenario: Zgodność z Tab. 4
- **WHEN** wiersz papera jest liczony dla seeda 0 przy 2 wątkach
- **THEN** accuracy dla k = 1..5 wynoszą 0.7913306451612904, 0.9390120967741935, 0.9788306451612904, 0.9858870967741935, 0.9863911290322581

### Requirement: Kryterium jakości
Referencją SHALL być strojony `mlp-paper`. Dla każdego k tolerancja to max(2·σ referencji, 0.01), z σ po seedach (ddof=1). Kandydat spełnia kryterium, gdy dla każdego k = 1..5 jego średnie accuracy jest nie niższe niż średnia referencji minus tolerancja.

#### Scenario: Kandydat w tolerancji
- **WHEN** referencja ma dla k = 3 średnią 0.975 i σ 0.006, a kandydat średnią 0.965
- **THEN** tolerancja wynosi 0.012 i kandydat spełnia kryterium dla k = 3

#### Scenario: Kandydat poniżej tolerancji dla jednego k
- **WHEN** kandydat spełnia kryterium dla k = 2..5, a dla k = 1 jego średnia jest niższa od średniej referencji o więcej niż tolerancja
- **THEN** kandydat nie spełnia kryterium jakości

### Requirement: Wybór zwycięzcy
Zwycięzcą SHALL być kandydat spełniający kryterium jakości z najmniejszą liczbą mnożeń-dodawań; przy remisie decyduje mniejsza liczba parametrów. Referencja MUST NOT być zwycięzcą. Gdy żaden kandydat nie spełnia kryterium, raport MUST to stwierdzać wprost.

#### Scenario: Obie miary się rozchodzą
- **WHEN** kryterium spełniają `cnn-neigh` (2 161 parametrów, 157 584 mnożeń-dodawań) i `mlp-30` (25 069 parametrów, 24 990 mnożeń-dodawań)
- **THEN** zwycięzcą jest `mlp-30`, a raport pokazuje obu kandydatów w obu miarach

#### Scenario: Brak zwycięzcy
- **WHEN** żaden kandydat poza referencją nie spełnia kryterium
- **THEN** raport podaje, że zwycięzcy nie ma

### Requirement: Remisy w wyborze łatek
Ewaluacja kandydatów eksperymentu architektury oraz `bif-mnist` z siecią ważności inną niż domyślna SHALL zostawiać dokładnie k łatek o największym wyniku; przy równych wynikach MUST wygrywać łatka o mniejszym indeksie. Gdy na granicy k-tej łatki nie ma remisu, wybrane łatki MUST być te same, które zostawia ewaluacja z papera. Domyślna ścieżka `bif-mnist` i wiersz papera MUST nadal używać ewaluacji z papera bez zmian. Wyciek etykiety MUST być liczony na tych samych łatkach co accuracy.

#### Scenario: Remis na granicy
- **WHEN** dwie łatki mają ten sam wynik, a tylko jedna mieści się w k
- **THEN** zostaje dokładnie k łatek, w tym ta z remisujących o mniejszym indeksie, i przebieg kończy się bez błędu

#### Scenario: Brak remisu
- **WHEN** żadne dwie łatki na granicy k-tej nie mają równego wyniku
- **THEN** wybrane łatki są identyczne z tymi, które zostawia ewaluacja z papera

### Requirement: Wyciek etykiety diagnostycznie
Dla każdego kandydata i każdego k = 1..5 SHALL być liczona różnica w wyborze łatek między klasami na zbiorze testowym: suma po łatkach wartości bezwzględnej różnicy częstości wyboru łatki w obu klasach. Wartość MUST być w raporcie i MUST NOT wpływać na kryterium jakości ani wybór zwycięzcy.

#### Scenario: Ten sam wybór w obu klasach
- **WHEN** kandydat wybiera te same łatki dla każdego obrazu
- **THEN** wyciek wynosi 0 dla każdego k

#### Scenario: Wysoki wyciek nie zmienia statusu
- **WHEN** kandydat spełnia kryterium jakości i ma najwyższy wyciek spośród kandydatów
- **THEN** jego status i udział w wyborze zwycięzcy się nie zmieniają

### Requirement: Zapis i wznawianie
Każdy zakończony przebieg (kandydat, learning rate, etap, seed) SHALL zostać dopisany do pliku wyników w `outputs/importance-network/` z metryką dla każdego k, kosztem, czasem uczenia, wyciekiem, liczbą wątków i znacznikiem czasu. Ponowne uruchomienie MUST pominąć przebiegi już obecne w pliku, chyba że użytkownik poda `--force`.

#### Scenario: Wznowienie po przerwaniu
- **WHEN** eksperyment zostaje przerwany po części przebiegów i uruchomiony ponownie
- **THEN** liczone są tylko brakujące przebiegi, a zapisane rekordy pozostają bez zmian

### Requirement: Osobny raport
Komenda `bif-importance-network --report` SHALL wygenerować z pliku wyników raport `docs/importance-network/mnist-architecture.md`. Raport MUST zawierać dla każdego kandydata: parametry, mnożenia-dodawania, wybrany learning rate, accuracy ± std dla k = 1..5, status, wyciek i czas uczenia, a także wiersz papera, referencję i zwycięzcę. Raport reprodukcji `docs/reproduction/bif-paper-results.md` MUST pozostać bez zmian.

#### Scenario: Raport z kompletnych wyników
- **WHEN** plik wyników zawiera oba etapy dla wszystkich kandydatów i użytkownik uruchamia `bif-importance-network --report`
- **THEN** powstaje `docs/importance-network/mnist-architecture.md` z 13 kandydatami posortowanymi po mnożeniach-dodawaniach, wierszem papera, referencją i zwycięzcą

#### Scenario: Raport reprodukcji nietknięty
- **WHEN** eksperyment architektury zostaje policzony i zaraportowany
- **THEN** `bif-reproduce --report` daje ten sam raport co przed zmianą
