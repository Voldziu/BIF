# Sprawdzenie hipotezy o wycieku etykiety

Pytanie: czy accuracy post hoc nagradza zakodowanie klasy w **położeniu** wybranych łatek, a nie tylko wskazanie ważnych pikseli?

**Odpowiedź: tak.** Sam wybór łatek, bez żadnego piksela, wystarcza do rozpoznania klasy z accuracy 0.985 dla sieci z papera. Klasyfikator post hoc w większości przypadków idzie za położeniem łatek, a nie za pikselami obrazu.

Skrypt: [check_leak.py](check_leak.py), wyniki surowe w `outputs/importance-network/leak_check.json`. Te same sieci, learning rate i seedy co w etapie 2 eksperymentu (pełna część treningowa, zbiór testowy, seedy 0..4, 2 wątki). Kolumna „własne łatki” odtwarza liczby z raportu co do trzeciego miejsca po przecinku.

## Testy

- **Same łatki**: regresja logistyczna widzi tylko, które z 49 łatek zostały wybrane (maska 0/1, bez pikseli). Uczy się na maskach części treningowej, oceniana na zbiorze testowym.
- **Łatki od tej samej klasy**: obraz zachowuje swoje piksele, ale dostaje wybór łatek innego obrazu tej samej klasy.
- **Łatki od przeciwnej klasy**: to samo, ale dawca jest z przeciwnej klasy. Wynik poniżej 0.5 oznacza, że klasyfikator post hoc przewiduje klasę dawcy.
- **Losowe łatki**: k łatek losowo, jako dolny poziom.

## Wyniki (średnia z 5 seedów)

k = 5:

| Sieć | Własne łatki (raport) | Same łatki | Łatki od tej samej klasy | Łatki od przeciwnej klasy | Losowe łatki |
|---|---|---|---|---|---|
| `mlp-paper` | 0.985 | 0.985 | 0.979 | 0.254 | 0.564 |
| `mlp-30` | 0.914 | 0.965 | 0.895 | 0.452 | 0.568 |
| `cnn-wide` | 0.926 | 0.935 | 0.899 | 0.502 | 0.561 |
| `cnn-local` | 0.883 | 0.891 | 0.823 | 0.568 | 0.563 |
| `global` | 0.862 | 0.509 | 0.862 | 0.862 | 0.565 |

k = 1:

| Sieć | Własne łatki (raport) | Same łatki | Łatki od tej samej klasy | Łatki od przeciwnej klasy | Losowe łatki |
|---|---|---|---|---|---|
| `mlp-paper` | 0.805 | 0.987 | 0.708 | 0.487 | 0.518 |
| `mlp-30` | 0.803 | 0.981 | 0.700 | 0.491 | 0.516 |
| `cnn-wide` | 0.792 | 0.962 | 0.694 | 0.495 | 0.517 |
| `cnn-local` | 0.666 | 0.806 | 0.597 | 0.510 | 0.518 |
| `global` | 0.752 | 0.509 | 0.752 | 0.752 | 0.516 |

## Co z tego wynika

1. **Sieć ważności z papera sama jest klasyfikatorem 3 vs 8 o accuracy 0.985–0.987 i zapisuje odpowiedź w położeniu łatek.** Dotyczy to każdego k, także k = 1: położenie jednej łatki zdradza klasę w 98.7% przypadków (po seedach 0.983–0.991).
2. **Accuracy post hoc nie przekracza tego, co da się odczytać z samych łatek.** Dla każdej sieci per instancja i każdego k kolumna „same łatki” jest nie niższa niż „własne łatki”. Piksele nic do tego nie dokładają; przy małym k klasyfikator post hoc odczytuje położenie gorzej niż regresja logistyczna (0.805 wobec 0.987).
3. **Klasyfikator post hoc idzie za położeniem.** Z łatkami od obrazu przeciwnej klasy sieć z papera ma przy k = 5 accuracy 0.254: w trzech przypadkach na cztery klasyfikator przewiduje klasę dawcy, mimo że widzi piksele właściwego obrazu. Z łatkami od innego obrazu tej samej klasy wynik prawie się nie zmienia (0.979 wobec 0.985), więc wybór dopasowany do konkretnego obrazu nie jest potrzebny.
4. **Wyciek nie jest cechą samej sieci z papera.** Mają go wszystkie sieci per instancja, także `cnn-local` z polem recepcyjnym 4x4 (0.891 z samych łatek przy k = 5). Sieć z papera wygrywa, bo najlepiej klasyfikuje.
5. **`global` jest jedynym kandydatem bez wycieku** (0.509 z samych łatek, zamiana łatek nic nie zmienia). Jego 0.862 przy k = 5 to accuracy z samych pikseli w stałych miejscach.

## Wniosek dla eksperymentu architektury

Kryterium „accuracy post hoc nie gorsze niż `mlp-paper`” mierzy głównie to, jak dobrze sieć ważności sama rozpoznaje cyfrę. Brak zwycięzcy nie znaczy więc, że mniejsze sieci gorzej wskazują ważne łatki; znaczy, że gorzej klasyfikują. Tej miary nie da się użyć do odpowiedzi na pytanie o jakość wyjaśnień.

## Zastrzeżenia

- Regresja logistyczna jest dolnym oszacowaniem informacji o klasie zawartej w masce; mocniejszy model odczytałby co najwyżej więcej.
- Test z zamianą łatek nie rozdziela w pełni położenia od treści: po nałożeniu łatek ósemki na trójkę część łatek jest pusta, a pusta łatka też jest informacją. Rozstrzygający jest test „same łatki”, w którym pikseli nie ma wcale.
- Zależność wyboru łatek od klasy nie musi być błędem metody: trójkę od ósemki odróżnia brak tuszu po lewej stronie. Problemem jest miara, która tej zależności nie odróżnia od trafnego wskazania pikseli.
- Sprawdzone tylko dla BIF na MNIST 3 vs 8 z łatkami 4x4. L2X i INVASE z Tab. 4 papera nie były sprawdzane; opis tego zjawiska w literaturze to Jethani i in., arXiv:2103.01890.
