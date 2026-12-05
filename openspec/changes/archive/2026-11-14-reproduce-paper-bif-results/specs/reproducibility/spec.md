# Spec Delta

## MODIFIED Requirements

### Requirement: Niezmienność obliczeń
Zmiany porządkowe MUST NOT zmieniać algorytmu, domyślnych hiperparametrów ani kolejności zużycia RNG. Wartością referencyjną jest MCC dla xor z `--seed 0`, zapisane osobno dla każdej maszyny w pliku referencji w repozytorium. Kluczem jest odcisk środowiska: system, architektura, procesor, wersja torch i liczba wątków torch. Wynik zależy od tych czynników przez kolejność redukcji float. Historyczna wartość z maszyny autora refaktoru (commit `6b2dbb1`) to 0.3476388888888889. Nową maszynę dodaje się jawnie, uruchamiając kod, o którym wiadomo, że nie zmienia wyników.

#### Scenario: Wartość referencyjna xor
- **WHEN** na maszynie zapisanej w pliku referencji uruchomiono `bif --dataset xor --seed 0` z domyślnymi parametrami
- **THEN** zalogowane MCC jest dokładnie równe wartości zapisanej dla tego odcisku środowiska

#### Scenario: Maszyna bez referencji
- **WHEN** test wartości referencyjnej jest uruchamiany na maszynie, której odcisku nie ma w pliku referencji
- **THEN** test jest pomijany z komunikatem, jak dopisać referencję, i nie przechodzi po cichu

#### Scenario: Dopisanie referencji
- **WHEN** użytkownik uruchamia test z jawnym przełącznikiem zapisu referencji
- **THEN** wartość MCC i odcisk środowiska zostają dopisane do pliku referencji, bez nadpisywania istniejących wpisów
