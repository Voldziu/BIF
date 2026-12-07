# Design

## Context

Motywacja: patrz proposal.md, sekcja Why. Tu tylko stan kodu, który kształtuje podejście.

- Sieć ważności MNIST (`BigMnistPatchSelector`) przyjmuje spłaszczony obraz (784) i zwraca 49 wyników, po jednym na łatkę 4x4, powielonych do 784. `SwitchNetWrapper` nakłada softplus, normalizuje i podaje `x * phi / sum(phi)` do zamrożonego modelu g. Uczenie to sama entropia krzyżowa (point estimate, bez KL).
- `do_featimp_exp` tworzy model g, potem sieć ważności, a dopiero potem uczy g. Inicjalizacja sieci ważności zużywa RNG, więc dwie różne architektury dałyby przy tym samym seedzie dwa różne modele g.
- Ewaluacja zostawia k łatek o największej ważności, zeruje resztę i mierzy accuracy zapisanym klasyfikatorem post hoc (`bin_classifier_a3_b8.pt`).
- Loader MNIST ma tylko część treningową i testową; podziału walidacyjnego nie ma.
- `bif-reproduce` liczy komórkę Tab. 4 domyślnymi ustawieniami `bif-mnist` i porównuje ją z wartością papera. Nowy eksperyment nie ma wartości papera.
- `class_gap` w `bif.reproduce.leak` przyjmuje dowolną maskę n x d i etykiety, więc nadaje się do łatek.

## Goals / Non-Goals

**Goals:**
- Porównanie, w którym jedyną różnicą między kandydatami jest sieć ważności i jej learning rate.
- Koszt policzony tak, żeby nie zależał od maszyny.
- Wyniki z papera (Tab. 4) bit w bit takie same jak dotąd.

**Non-Goals:**
- Uogólnienie kodu na inne rozmiary łatek. Stała 16 pikseli na łatkę w ewaluacji zostaje; usunie ją zmiana o rozmiarze łatki.
- Optymalizacja czasu działania konwolucji na CPU.
- Zmiana kolejności tworzenia modeli w ścieżce z papera.

## Decisions

### 1. Kandydat to wymienna sieć o tym samym interfejsie

Każdy kandydat przyjmuje obraz jako 784 wartości i zwraca 784 wyniki: 49 wyników łatek powielonych 4x4. Reszta toru (softplus, normalizacja, model g, ewaluacja) jest wspólna i niezmieniona. Kandydaci są wybierani po nazwie.

Alternatywa: osobny tor dla sieci konwolucyjnych. Odrzucona, bo różnice w torze mieszałyby się z różnicami architektury.

### 2. Zestaw kandydatów

Sieć ważności daje jeden wynik na łatkę. **Pole recepcyjne** wyniku to zbiór pikseli obrazu, które mogą na ten wynik wpłynąć.

```
 jeden wynik latki widzi:

 cnn-local      cnn-neigh      cnn-wide         mlp-*
 +--+           +----+         +----------+     +----------------+
 |##|           | ## |         |          |     |                |
 +--+           | ## |         |    ##    |     |       ##       |
 4x4            +----+         |          |     |                |
 (sama latka)   6x6            +----------+     +----------------+
                               14x14            28x28 (caly obraz)
```

- **mlp-paper**: obecna sieć. Każdy wynik liczy się ze wszystkich 784 pikseli. Sieć nie zna geometrii obrazu: piksele to pozycje na liście, więc tego, jak wygląda kreska, uczy się osobno dla każdego miejsca. Stąd liczba parametrów.
- **mlp-300 … mlp-3**: ta sama zasada z jedną warstwą ukrytą o podanej szerokości. To kontrola: bez niej dobry wynik sieci konwolucyjnej mógłby znaczyć tylko tyle, że obecna sieć jest za duża.
- **cnn-local**: jeden mały filtr przesuwany po obrazie co 4 piksele trafia dokładnie w każdą łatkę. Wynik łatki zależy tylko od jej 16 pikseli. Ten sam filtr działa we wszystkich 49 miejscach, dlatego parametrów jest tak mało. Odpowiada na pytanie „czy ta łatka sama w sobie wygląda na ważną”.
- **cnn-neigh**: najpierw filtr 3x3 ogląda każdy piksel razem z najbliższymi sąsiadami (to wystarcza do wykrycia krawędzi kreski), potem ten sam krok co 4 piksele. Wynik zależy od łatki i pierścienia jednego piksela wokół niej: okno 6x6.
- **cnn-wide**: dodatkowa warstwa 3x3 na siatce 7x7 łatek, więc każda łatka dostaje informację od ośmiu sąsiednich. Okno 14x14, czyli ćwierć obrazu.
- **-half**: ta sama sieć z połową kanałów. Sprawdza, czy sieć konwolucyjna może być tania także w obliczeniach, a nie tylko w parametrach.
- **global**: bez sieci. 49 uczonych liczb, ten sam ranking łatek dla każdego obrazu (wariant globalny BIF na łatkach). Pokazuje, ile w ogóle daje wybór per instancja.

Nawet `cnn-local` nie jest w pełni lokalna w działaniu: wyniki są normalizowane po wszystkich łatkach, a k najlepszych wybiera się z całego obrazu.

| Nazwa | Warstwy (kanały) | Pole recepcyjne | Parametry | Mnożenia-dodawania |
|---|---|---|---|---|
| mlp-paper | 784-300-300-49, BatchNorm | 28x28 | 341 749 | 339 900 |
| mlp-300 | 784-300-49 | 28x28 | 250 249 | 249 900 |
| mlp-100 | 784-100-49 | 28x28 | 83 449 | 83 300 |
| mlp-30 | 784-30-49 | 28x28 | 25 069 | 24 990 |
| mlp-10 | 784-10-49 | 28x28 | 8 389 | 8 330 |
| mlp-3 | 784-3-49 | 28x28 | 2 551 | 2 499 |
| cnn-wide | 3x3 (8), 4x4 krok 4 (16), 3x3 (16), 1x1 (1) | 14x14 | 4 481 | 270 480 |
| cnn-wide-half | 3x3 (4), 4x4 krok 4 (8), 3x3 (8), 1x1 (1) | 14x14 | 1 153 | 81 928 |
| cnn-neigh | 3x3 (8), 4x4 krok 4 (16), 1x1 (1) | 6x6 | 2 161 | 157 584 |
| cnn-neigh-half | 3x3 (4), 4x4 krok 4 (8), 1x1 (1) | 6x6 | 569 | 53 704 |
| cnn-local | 4x4 krok 4 (8), 1x1 (1) | 4x4 | 145 | 6 664 |
| cnn-local-half | 4x4 krok 4 (4), 1x1 (1) | 4x4 | 73 | 3 332 |
| global | 49 wolnych wyników | brak | 49 | 0 |

Warstwy 3x3 mają dopełnienie zerami o 1, żeby zachować rozmiar. Między warstwami ReLU, bez BatchNorm w sieciach konwolucyjnych i w wąskich MLP.

Liczby pokazują, że obie miary kosztu się rozchodzą: `cnn-neigh` ma 158 razy mniej parametrów niż `mlp-paper`, ale tylko 2,2 razy mniej mnożeń-dodawań, a `mlp-30` jest od niej tańszy w obliczeniach. Stąd decyzja 7.

### 3. Jak liczony jest koszt

- **Parametry**: liczba uczonych parametrów sieci ważności.
- **Mnożenia-dodawania**: na jedno wyjaśnienie, czyli jedno przejście jednego obrazu przez sieć ważności. Liczone analitycznie z kształtów warstw: warstwa liniowa to wejścia x wyjścia, konwolucja to wysokość x szerokość wyjścia x kanały wyjścia x kanały wejścia x pole filtra. Nie liczą się: obciążenia, ReLU, BatchNorm (przy wnioskowaniu składa się z warstwą liniową), softplus, powielanie do 784 i normalizacja, bo są wspólne dla wszystkich kandydatów albo pomijalne.
- **Czas uczenia** sieci ważności jest zapisywany przy wyniku razem z liczbą wątków, jako miara pomocnicza. Przebieg trwa kilka sekund, a każdy krok uczenia zawiera też przejście przez g, więc czas słabo rozróżnia kandydatów.

Alternatywa: biblioteka do liczenia FLOP-ów. Odrzucona: nowa zależność dla sześciu typów warstw, a wynik analityczny da się sprawdzić testem z tabeli powyżej.

### 4. Ten sam model g dla wszystkich kandydatów w seedzie

Model g jest wyznaczany raz na parę (seed, podział danych) dokładnie w kolejności z papera: seed, dane, g, sieć ważności z papera, uczenie g. Daje to te same wagi g co przebieg Tab. 4 dla tego seeda. Każdy kandydat dostaje kopię tych wag. Przed utworzeniem sieci kandydata RNG jest ustawiane na wartość pochodną seeda, żeby inicjalizacja i kolejność danych były powtarzalne i takie same niezależnie od tego, kto liczył g.

Ścieżka `bif-mnist` z domyślną architekturą nie przechodzi przez ten mechanizm i zostaje bez zmian.

Alternatywa: tworzyć sieć ważności po nauczeniu g. Odrzucona, bo zmienia zużycie RNG w ścieżce z papera, a więc wartości Tab. 4.

### 5. Podział walidacyjny i strojenie

- Podział: 20% części treningowej jako walidacja, losowany osobnym generatorem zależnym od seeda, tak żeby nie zużywać globalnego RNG. Bez opcji podziału dane i wyniki są takie same jak dotąd.
- Etap 1 (wybór): każdy kandydat, learning rate 1e-3, 3e-3 i 1e-2, seedy 0 i 1 (jak `VAL_SEEDS` w reprodukcji). Model g i sieć ważności uczą się na 80%, accuracy post hoc liczy się na walidacji. Wygrywa learning rate z najwyższą średnią po seedach i po k = 1..5; przy remisie mniejszy.
- Etap 2 (wynik): wybrany learning rate, pełna część treningowa, zbiór testowy, seedy 0..4.
- `global` też przechodzi przez siatkę, bo ma learning rate.

### 6. Wiersz referencyjny papera i referencja kryterium

- **Wiersz papera**: `mlp-paper` z learning rate 3e-3, bez strojenia, ścieżką z papera. Służy jako powiązanie z Tab. 4 i jako test poprawności (decyzja 10). Nie jest kandydatem.
- **Referencja kryterium**: strojony `mlp-paper` z etapu 2. Porównanie strojonego ze strojonym jest uczciwe; referencja nie strojona faworyzowałaby nowe sieci.

Dla każdego k: tolerancja = max(2·σ referencji, 0.01), σ po 5 seedach (ddof=1). Kandydat spełnia kryterium, gdy dla każdego k = 1..5 jego średnia jest nie niższa niż średnia referencji minus tolerancja. Statusy jak w reprodukcji (ZGODNE, LEPSZE, ROZNICA), liczone istniejącym kryterium z referencją w miejscu wartości papera.

### 7. Wybór zwycięzcy

Spośród kandydatów spełniających kryterium (bez referencji) wygrywa ten z najmniejszą liczbą mnożeń-dodawań; przy remisie mniejsza liczba parametrów. Raport pokazuje wszystkich kandydatów w obu miarach, więc czytelnik widzi też najmniejszą sieć w parametrach.

Jeśli wygra `global` (0 mnożeń-dodawań), to jest to prawidłowy wynik: znaczy, że przy tym zadaniu wybór per instancja nie jest potrzebny. Jeśli nikt nie spełni kryterium, raport to mówi, a zmiana o rozmiarze łatki użyje tylko `mlp-paper`.

### 8. Wyciek etykiety

Dla każdego k maska n x 49 wybranych łatek na zbiorze testowym trafia do `class_gap` razem z etykietami. Wartość 0 oznacza, że obie klasy wybierają te same łatki, 2k że zupełnie różne. Wynik jest w raporcie obok accuracy i nie wpływa na status: cyfry 3 i 8 mogą zasadnie potrzebować różnych łatek, bo brak tuszu po lewej stronie trójki nie da się pokazać pustą łatką.

Oczekiwanie do sprawdzenia: wyciek maleje razem z polem recepcyjnym, bo sieć z małym oknem nie rozpoznaje całej cyfry.

### 8a. Remisy w wyborze łatek

`hard_select_data` z papera zostawia piksele nie mniejsze od (16k)-tej największej wartości i sprawdza asercją, że jest ich dokładnie 16k. Na ścieżce z papera remisu nie ma, ale małe sieci konwolucyjne często dają kilku łatkom dokładnie ten sam wynik (`cnn-local` już po jednej epoce, także przy 10 epokach). Jeden obraz z remisem na granicy przerywa cały przebieg, a niepełna siatka wyklucza kandydata z etapu 2, więc porównanie byłoby stronnicze wobec sieci o małym polu recepcyjnym.

- W eksperymencie (wszyscy kandydaci, także `mlp-paper`) i w `bif-mnist` z nazwaną siecią spoza domyślnej ewaluacja zostawia dokładnie k łatek o największym wyniku; przy remisie wygrywa mniejszy indeks łatki (stabilne sortowanie). Wynik łatki to największa z jej 16 wartości: są kopiami jednej liczby, ale softplus liczony wielowątkowo potrafi je rozsunąć o 1 ulp.
- Bez remisu na granicy to dokładnie te łatki, które zostawia `hard_select_data`, więc dla `mlp-paper` wyniki się nie zmieniają (test).
- Wyciek (decyzja 8) liczy się na tych samych łatkach.
- Ścieżka z papera (domyślny `bif-mnist`, wiersz papera, Tab. 4) dalej używa `hard_select_data` z asercją: zmiana nie dotyka jej wyników.

Alternatywa: zostawić asercję i w raporcie wymienić kandydatów utraconych przez remisy. Odrzucona, bo traciłaby właśnie najtańsze sieci, o które chodzi w eksperymencie.

### 9. Uruchamianie, zapis i raport

- Nowa komenda `bif-importance-network`: lista kandydatów z kosztem, uruchomienie obu etapów, raport. Przyjmuje wybór kandydatów, liczbę seedów, `--jobs`, `--threads-per-job` i `--force`, jak `bif-reproduce`.
- Zapis: `outputs/importance-network/results.jsonl`, jeden rekord na (kandydat, learning rate, etap, seed, k), z kosztem, czasem uczenia, wyciekiem i odciskiem środowiska. Używa istniejących funkcji zapisu i wznawiania z `bif.reproduce.store` ze wskazaną ścieżką. Każdy przebieg jest dopisywany zaraz po zakończeniu, także przy `--jobs` > 1: proces roboczy przekazuje rekordy rodzicowi przez kolejkę, więc przerwanie traci tylko przebiegi w toku, a nie całą grupę (seed, etap).
- Raport: `docs/importance-network/mnist-architecture.md`, generowany z pliku wyników. Tabela kandydatów posortowana po mnożeniach-dodawaniach: koszt, wybrany learning rate, accuracy ± std dla k = 1..5, status, wyciek, czas uczenia; pod nią wiersz papera, referencja i zwycięzca. Do tego wykres accuracy względem kosztu w obu miarach.

Alternatywa: nowe komórki w `bif-reproduce`. Odrzucona: tamten raport porównuje każdą komórkę z wartością papera i liczy bilans reprodukcji, a te wyniki nie mają wartości papera.

### 10. Weryfikacja zgodności wyników

- **Tab. 4 bez zmian**: `bif-reproduce --cells mnist` na seedach 0..4 przy 2 wątkach daje wartości identyczne z zapisanymi w `outputs/reproduction/results.jsonl`. Dla seeda 0 i k = 1..5: 0.7913306451612904, 0.9390120967741935, 0.9788306451612904, 0.9858870967741935, 0.9863911290322581.
- **Wiersz papera w nowym eksperymencie**: te same wartości co wyżej dla każdego seeda. To sprawdza jednocześnie, że współdzielony g ma wagi z przebiegu Tab. 4.
- **Referencja xor**: `--seed 0` daje MCC = 0.3476388888888889 (`tests/test_smoke.py`).
- **Koszt**: test porównuje policzone parametry i mnożenia-dodawania każdego kandydata z tabelą z decyzji 2; liczba parametrów dodatkowo z faktyczną liczbą parametrów modułu.

## Risks / Trade-offs

- [Klasyfikator post hoc uczył się na całej części treningowej, także na próbkach walidacyjnych] → accuracy na walidacji jest zawyżone, ale jednakowo dla wszystkich; służy tylko do wyboru learning rate w obrębie kandydata. Wyniki końcowe pochodzą ze zbioru testowego.
- [13 kandydatów i 5 seedów: ktoś może spełnić kryterium przypadkiem] → kryterium musi być spełnione dla wszystkich pięciu k; raport podaje σ i status każdego k osobno.
- [Wybór learning rate na dwóch seedach] → ta sama procedura co w reprodukcji; siatka ma tylko trzy wartości.
- [Mnożenia-dodawania nie przekładają się wprost na czas na CPU] → czas uczenia jest w raporcie jako miara pomocnicza; wniosków o szybkości nie opieramy na nim.
- [Maskowane obrazy są spoza rozkładu klasyfikatora post hoc] → ten sam protokół co w paperze i taki sam dla każdego kandydata.
- [Stałe 10 epok może nie wystarczać małym sieciom] → rekord zawiera stratę po każdej epoce, więc widać, czy uczenie się wysyciło; dłuższe uczenie to osobna decyzja.
