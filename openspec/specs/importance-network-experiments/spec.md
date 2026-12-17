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

### Requirement: Klasyfikator oceniający z losowymi maskami
Odporna ocena SHALL używać klasyfikatora oceniającego uczonego na części treningowej MNIST 3 vs 8, w którym każdy obraz ma zachowane losowo wybrane łatki, a pozostałe wyzerowane. Wybór łatek w uczeniu MUST być niezależny od obrazu i od etykiety. Klasyfikator MUST dostawać na wejściu, oprócz pikseli, informację o tym, które łatki zachowano. Celem uczenia MUST być prawdziwa etykieta. Zbiór testowy MUST NOT brać udziału w uczeniu.

#### Scenario: Maska niezależna od etykiety
- **WHEN** klasyfikator oceniający jest uczony
- **THEN** rozkład zachowanych łatek jest taki sam dla obrazów obu klas

#### Scenario: Liczby zachowanych łatek
- **WHEN** klasyfikator oceniający jest uczony
- **THEN** każda liczba zachowanych łatek od 1 do 5 występuje w uczeniu z jednakowym prawdopodobieństwem

#### Scenario: Powtarzalność
- **WHEN** klasyfikator oceniający jest uczony dwa razy z tym samym seedem
- **THEN** oba uczenia dają identyczne wagi

### Requirement: Wystarczalność treści
Dla każdego kandydata, seeda i k = 1..5 odporna ocena SHALL podawać wystarczalność treści: accuracy klasyfikatora oceniającego względem prawdziwej etykiety na obrazach testowych, w których zachowano k łatek o najwyższej ważności. Wybór k łatek MUST stosować tę samą regułę remisów co ewaluacja kandydatów w eksperymencie architektury.

#### Scenario: Ten sam wybór łatek co w eksperymencie architektury
- **WHEN** odporna ocena liczy kandydata dla seeda i k
- **THEN** zachowane łatki są tymi samymi, na których policzono accuracy post hoc tego kandydata w etapie 2

#### Scenario: Wybór niezależny od obrazu
- **WHEN** kandydatem jest `global`
- **THEN** wystarczalność treści nie zmienia się po zamianie wyboru łatek między obrazami

### Requirement: Wierność względem g
Dla każdego kandydata, seeda i k = 1..5 odporna ocena SHALL podawać wierność względem g: zmianę odpowiedzi modelu g po wyzerowaniu k łatek o najwyższej ważności, liczoną względem odpowiedzi g na pełnym obrazie. Raportowane MUST być dwie wielkości: odsetek obrazów, dla których g zmienia przewidywaną klasę, oraz średni spadek prawdopodobieństwa klasy przewidzianej przez g na pełnym obrazie. Modelem g MUST być ten sam model, na którym uczono danego kandydata.

#### Scenario: Usunięcie niczego nie zmienia odpowiedzi
- **WHEN** usuwane łatki są w danym obrazie puste
- **THEN** spadek prawdopodobieństwa dla tego obrazu wynosi 0 i klasa się nie zmienia

#### Scenario: Punkt odniesienia to odpowiedź g
- **WHEN** g myli się na pełnym obrazie i po usunięciu łatek dalej przewiduje tę samą klasę
- **THEN** obraz nie jest liczony jako zmiana klasy

### Requirement: Poziomy odniesienia z losowych łatek
Odporna ocena SHALL podawać dla każdego seeda i k poziomy odniesienia: wystarczalność treści i wierność względem g dla k łatek wylosowanych jednostajnie oraz wierność względem g dla k łatek wylosowanych spośród łatek zawierających tusz. Losowanie MUST zależeć tylko od seeda i MUST NOT zmieniać wyników kandydatów.

#### Scenario: Losowanie nie wpływa na kandydatów
- **WHEN** odporna ocena jest liczona z poziomami odniesienia i bez nich
- **THEN** wyniki kandydatów są identyczne

#### Scenario: Obraz z mniej niż k łatkami z tuszem
- **WHEN** obraz ma mniej niż k łatek zawierających tusz
- **THEN** usuwane są wszystkie łatki z tuszem, a brakujące losowane są z pozostałych

### Requirement: Ocena tych samych sieci ważności
Odporna ocena SHALL liczyć nowe miary na sieciach ważności uczonych tak samo jak w etapie 2 eksperymentu architektury: ten sam model g, ten sam seed kandydata, learning rate wybrany w etapie 1, zbiór testowy, seedy 0..4. Accuracy post hoc policzone przy okazji MUST być identyczne z zapisanym w wynikach etapu 2.

#### Scenario: Zgodność z etapem 2
- **WHEN** odporna ocena kończy przebieg kandydata i seeda
- **THEN** accuracy post hoc dla k = 1..5 jest identyczne z rekordami etapu 2 tego kandydata i seeda

#### Scenario: Brak wyników etapu 1
- **WHEN** plik wyników nie zawiera learning rate wybranego dla kandydata
- **THEN** odporna ocena tego kandydata kończy się błędem wskazującym brakujący etap i nie uczy żadnego modelu

### Requirement: Kryterium odporne
Kandydat SHALL spełniać kryterium odporne dla danej miary, jeśli dla każdego k = 1..5 jego średnia z 5 seedów nie jest niższa od średniej `mlp-paper` o więcej niż max(2·σ, 0.01), gdzie σ to odchylenie standardowe `mlp-paper` dla tej miary i k. Kryterium MUST być liczone osobno dla wystarczalności treści i dla spadku prawdopodobieństwa g. Zwycięzcą odpornym MUST być kandydat spełniający oba kryteria przy najmniejszej liczbie mnożeń-dodawań; przy remisie decyduje liczba parametrów.

#### Scenario: Kandydat spełnia jedno kryterium
- **WHEN** kandydat mieści się w tolerancji dla wystarczalności treści, a dla spadku prawdopodobieństwa g nie
- **THEN** raport pokazuje oba statusy osobno i kandydat nie jest zwycięzcą odpornym

#### Scenario: Brak zwycięzcy odpornego
- **WHEN** żaden kandydat nie spełnia obu kryteriów
- **THEN** raport stwierdza brak zwycięzcy odpornego

#### Scenario: Dotychczasowe kryterium bez zmian
- **WHEN** odporna ocena jest policzona
- **THEN** status kandydatów i zwycięzca według accuracy post hoc w raporcie architektury są takie same jak przed zmianą

### Requirement: Diagnostyka poprawności miary
Odporna ocena SHALL raportować dwa testy samej miary, bez wpływu na status kandydatów: koder etykiety, czyli wybór łatek zależny wyłącznie od prawdziwej klasy obrazu, oceniony accuracy post hoc i wystarczalnością treści; oraz dla każdego kandydata wystarczalność treści po podstawieniu łatek wybranych dla obrazu przeciwnej klasy. Dla każdego kandydata MUST być też podana accuracy rozpoznania klasy z samej listy wybranych łatek.

#### Scenario: Koder etykiety w raporcie
- **WHEN** raport odpornej oceny jest generowany
- **THEN** zawiera wiersz kodera etykiety z accuracy rozpoznania klasy z samych łatek równą 1 oraz z jego wynikiem w starej i nowej mierze

#### Scenario: Diagnostyka nie zmienia statusu
- **WHEN** kandydat ma niską wystarczalność treści po zamianie łatek
- **THEN** jego status w kryterium odpornym się nie zmienia

### Requirement: Zapis i raport odpornej oceny
Komenda `bif-importance-network` SHALL mieć tryb odpornej oceny, który zapisuje wyniki do osobnego pliku w `outputs/importance-network/`, wznawia przerwany przebieg bez ponownego liczenia zapisanych wyników i generuje raport `docs/importance-network/mnist-robust-eval.md`. Tryb ten MUST NOT zmieniać pliku wyników eksperymentu architektury ani raportu `mnist-architecture.md`.

#### Scenario: Wznowienie po przerwaniu
- **WHEN** tryb odpornej oceny jest uruchomiony drugi raz po przerwaniu
- **THEN** liczone są tylko brakujące przebiegi

#### Scenario: Raport
- **WHEN** użytkownik generuje raport odpornej oceny z kompletem wyników
- **THEN** raport zawiera dla 13 kandydatów i k = 1..5 obie miary z poziomami odniesienia, oba statusy kryterium odpornego, zwycięzcę odpornego albo stwierdzenie jego braku, diagnostykę miary oraz accuracy post hoc z eksperymentu architektury dla porównania

#### Scenario: Pliki eksperymentu architektury nietknięte
- **WHEN** tryb odpornej oceny kończy pełny przebieg i generuje raport
- **THEN** `results.jsonl` eksperymentu architektury i `mnist-architecture.md` mają tę samą zawartość co przed przebiegiem
