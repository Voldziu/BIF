# Spec Delta

## MODIFIED Requirements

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
