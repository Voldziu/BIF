# Spec Delta

## ADDED Requirements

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
