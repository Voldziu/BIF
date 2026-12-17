# Wnioski: architektura sieci ważności na MNIST 3 vs 8

Plik pisany ręcznie; `bif-importance-network --report` ani `--robust --report` go nie nadpisują. Liczby pochodzą z [mnist-architecture.md](mnist-architecture.md) i z `outputs/importance-network/results.jsonl` (740 rekordów, przebieg z 2026-12-05, M5 Pro, 2 wątki, 10,5 minuty seryjnie).

## Wynik

**Zwycięzcy nie ma.** Żaden z 12 kandydatów nie mieści się w tolerancji względem strojonego `mlp-paper` dla wszystkich k. Następna zmiana (rozmiar łatki) używa `mlp-paper`.

- Dla k = 1 mieszczą się wszystkie MLP, `cnn-wide` i `global`, ale tolerancja jest tam szeroka (0.070), bo sama referencja ma σ = 0.035.
- Dla k = 2..5 nie mieści się nikt. Najbliżej przy k = 5 są `cnn-wide` i `mlp-100` (0.926 wobec 0.985 referencji, tolerancja 0.010), czyli brakuje około 6 punktów procentowych.
- Wiersz papera zgadza się z Tab. 4 bit w bit dla wszystkich 25 wartości (seedy 0..4, k = 1..5).

## Koszt a jakość

- **Sama liczba parametrów nie tłumaczy wyniku.** `mlp-300` ma 73% parametrów `mlp-paper`, a przy k = 3 daje 0.883 ± 0.059 wobec 0.972 ± 0.016. `mlp-30` (7% parametrów) daje 0.904, czyli tyle samo co `mlp-300`. Między 30 a 300 neuronami jakość się nie zmienia; skok jest dopiero między `mlp-300` a `mlp-paper`.
- **Eksperyment nie rozdziela, skąd ten skok.** `mlp-paper` różni się od `mlp-300` dwiema rzeczami naraz: drugą warstwą ukrytą i BatchNorm. Do rozstrzygnięcia potrzebny byłby kandydat 784-300-300-49 bez BatchNorm albo `mlp-300` z BatchNorm.
- **Sieci konwolucyjne są stabilne, ale słabsze.** `cnn-wide` (4 481 parametrów, 76 razy mniej niż `mlp-paper`) ma najmniejszy rozrzut między seedami przy k = 4 i 5 (σ 0.008 i 0.006) i dorównuje najlepszym wąskim MLP, ale nie referencji. `cnn-local` kończy na 0.883 przy k = 5.
- **Konwolucja nie jest tania w obliczeniach na CPU.** `cnn-wide` uczy się 13.0 s, `mlp-paper` 2.5 s, mimo że ma mniej mnożeń-dodawań (270 480 wobec 339 900).
- **`global` nie jest dolną granicą.** Przy k = 3 daje 0.830, więcej niż obie sieci `cnn-local`, ale z σ = 0.135: wynik zależy od tego, które łatki trafią do rankingu w danym seedzie.

## Wyciek etykiety

Oczekiwanie z design.md się potwierdza: wyciek rośnie z polem recepcyjnym. Przy k = 5 (maksimum 10):

| Sieć | Pole recepcyjne | Wyciek |
|---|---|---|
| `global` | brak | 0.00 |
| `cnn-local` | 4x4 | 3.52 |
| `cnn-neigh` | 6x6 | 3.88 |
| `cnn-wide` | 14x14 | 4.85 |
| `mlp-30` … `mlp-300` | 28x28 | 6.4 – 7.2 |
| `mlp-paper` | 28x28 | 9.06 |

`mlp-paper` wybiera dla trójek i ósemek prawie rozłączne łatki (9.06 na 10). Najwyższe accuracy ma więc sieć, której sam wybór łatek najmocniej zdradza klasę. Korelacja wycieku i accuracy przy k = 5 po 13 sieciach wynosi 0.61.

**Sprawdzone po eksperymencie** ([leak-check/wynik.md](leak-check/wynik.md)): hipoteza się potwierdza. Regresja logistyczna, która widzi tylko, które łatki wybrała sieć z papera (bez pikseli), rozpoznaje klasę z accuracy 0.985 przy każdym k, także przy k = 1. Po nałożeniu na obraz łatek wybranych dla obrazu przeciwnej klasy accuracy post hoc spada przy k = 5 do 0.254, czyli klasyfikator przewiduje klasę dawcy. Accuracy post hoc mierzy więc głównie to, jak dobrze sieć ważności sama klasyfikuje cyfrę. Kryterium „nie gorzej niż `mlp-paper`” nie nadaje się do oceny jakości wyjaśnień, a brak zwycięzcy nie znaczy, że mniejsze sieci gorzej wskazują ważne łatki.

## Zastrzeżenia do liczb

- **Dwa wiersze tabeli opisują rozbieżność uczenia, nie architekturę.** `cnn-wide-half` i `cnn-neigh-half` dostały z walidacji learning rate 0.01. Na zbiorze testowym strata doszła przy nim do NaN w 3 z 5 seedów (`cnn-wide-half`: seedy 0, 1, 4) i w 1 z 5 (`cnn-neigh-half`: seed 4). Te przebiegi mają accuracy 0.509, czyli poziom losowy. Na walidacji (seedy 0 i 1, 80% danych) te same sieci przy 0.01 się nie rozbiegły, za to `cnn-wide` i `cnn-neigh` rozbiegły się w obu seedach i dlatego dostały 0.001. Wybór learning rate na dwóch seedach nie wychwytuje więc niestabilności.
- **Siatka learning rate jest za wąska dla części kandydatów.** 8 z 12 kandydatów wybrało wartość skrajną (0.001 albo 0.01). `mlp-paper` jest na siatkę niewrażliwy (0.933, 0.933, 0.930 na walidacji).
- **10 epok wystarcza.** Strata między 9. a 10. epoką nie zmienia się u żadnego kandydata w granicach 0.1 na sumie po 188 batchach.
- **Remisy.** Ewaluacja kandydatów zostawia dokładnie k łatek i przy remisie bierze łatkę o mniejszym indeksie (design.md, decyzja 8a). Bez tego `cnn-local` w ogóle nie dałoby się policzyć.
- **BatchNorm `mlp-paper` przy ewaluacji działa w trybie uczenia** (kod z papera, opisane w `REFACTOR_PROBLEMS.md`). Wyniki `mlp-paper` zależą przez to od składu batchy ewaluacyjnych; pozostałe sieci BatchNorm nie mają.

## Odporna ocena

Te same 65 sieci ważności (13 kandydatów, seedy 0..4) ocenione dwiema miarami, których wyciek nie podnosi; liczby z [mnist-robust-eval.md](mnist-robust-eval.md) (przebieg z 2026-12-17, M5 Pro, 2 wątki). Accuracy post hoc policzone przy okazji zgadza się bit w bit z etapem 2 we wszystkich 325 wartościach, więc to na pewno te same sieci i te same łatki.

**Czy nowa miara jest odporna.** Tak, według testu zamiany. Po podstawieniu łatek wybranych dla obrazu przeciwnej klasy wystarczalność treści `mlp-paper` przy k = 5 wynosi 0.913 (własne łatki: 0.935), podczas gdy accuracy post hoc spadało w tym teście do 0.254. Klasyfikator oceniający idzie więc za pikselami, nie za położeniem łatek. Koder etykiety, którego łatki zależą wyłącznie od klasy, ma wystarczalność treści 0.620 – 0.824 dla k = 1..5, czyli tyle co losowe łatki (0.628 – 0.831). Ten test nie pokazuje jednak różnicy między miarami: koder dostaje też w starej mierze tylko 0.50 – 0.51, bo klasyfikator post hoc nie zna jego sztucznego kodu (parzyste i nieparzyste łatki). Stara miara ulega wyciekowi wtedy, gdy położenie łatek pokrywa się z tym, co ten klasyfikator nauczył się rozpoznawać na pełnych obrazach, a to robi `mlp-paper`. Dwa klasyfikatory oceniające (seed 0 i 1) różnią się co najwyżej o 0.018.

**Wystarczalność treści przestaje faworyzować `mlp-paper`.** Wszystkie sieci per instancja mieszczą się przy k = 5 między 0.934 a 0.954 (poza dwiema sieciami `-half` z przebiegami NaN). `mlp-paper` ma 0.883 / 0.903 / 0.916 / 0.928 / 0.935 dla k = 1..5, a w accuracy post hoc 0.805 / 0.941 / 0.972 / 0.981 / 0.985. Kryterium spełnia 7 z 12 kandydatów, w tym `mlp-10` (8 330 mnożeń-dodawań, 41 razy mniej niż `mlp-paper`). `cnn-local`, `cnn-local-half` i `mlp-3` odpadają tylko przy k = 1. Najlepszy jest `global`, czyli ten sam zestaw łatek dla każdego obrazu: 0.928 przy k = 1 i 0.972 przy k = 5, status LEPSZE dla każdego k. W 3 vs 8 obszar, który odróżnia cyfry, jest prawie ten sam na każdym obrazie, więc dopasowanie łatek do obrazu nie daje w tej mierze nic ponad dobrze wybrany stały zestaw.

**Wierność względem g dalej faworyzuje `mlp-paper`.** Po usunięciu jego łatek g traci średnio 0.280 / 0.384 / 0.446 / 0.497 pewności dla k = 2..5, a zmienia klasę w 29 – 50% obrazów. Losowe łatki z tuszem dają 0.025 – 0.074. Drugi jest `mlp-300` (0.209 / 0.295 / 0.341 / 0.391), który mieści się w tolerancji tylko przy k = 1, 4 i 5. Żaden kandydat nie spełnia tego kryterium. `global` daje 0.289 przy k = 5, mniej niż MLP z 10 – 300 neuronami (0.319 – 0.391). Najsłabsze, nie licząc sieci `-half` z przebiegami NaN, są sieci konwolucyjne z małym polem recepcyjnym (`cnn-local-half`: 0.190, `cnn-local`: 0.222).

**Ranking względem accuracy post hoc.** Stara miara dawała `mlp-paper` wyraźne pierwsze miejsce dla k ≥ 2. W wystarczalności treści pierwsze miejsce zajmuje `global`, a sieci per instancja (bez sieci `-half` z przebiegami NaN) różnią się dla k ≥ 2 o około 0.02. W wierności względem g `mlp-paper` zostaje pierwszy, a dalej idą MLP w kolejności szerokości. Miary mówią więc o różnych rzeczach: łatki `mlp-paper` nie niosą więcej informacji o klasie niż łatki mniejszych sieci, ale lepiej trafiają w piksele, z których korzysta g.

**Zwycięzcy odpornego nie ma.** Siedmiu kandydatów spełnia kryterium wystarczalności treści, żaden nie spełnia kryterium spadku pewności g.

Zastrzeżenia: learning rate wszystkich kandydatów wybrano starą miarą (otwarte, poza zakresem tej zmiany); obraz z usuniętymi łatkami jest dla g spoza rozkładu uczenia; wynik dotyczy jednego zadania (3 vs 8) i łatek 4x4.

## Co z tego wynika dla dalszych zmian

1. Zmiana o rozmiarze łatki: tylko `mlp-paper`, zgodnie z design.md.
2. Miary odporne na wyciek są ([mnist-robust-eval.md](mnist-robust-eval.md)) i dają odpowiedź zależną od pytania. Jeśli wyjaśnienie ma wskazać łatki niosące informację o klasie, wystarcza `mlp-10`, a stały zestaw łatek (`global`) jest jeszcze lepszy. Jeśli ma wskazać łatki, z których korzysta g, żadna mniejsza sieć nie dorównuje `mlp-paper`. Wniosek „mała sieć nie wystarcza” jest więc uprawniony tylko w tym drugim sensie. Zmiana o rozmiarze łatki powinna raportować obie miary z poziomami odniesienia; główną jest wierność względem g, bo BIF ma wyjaśniać g.
3. Rozdzielenie głębokości od BatchNorm pozostaje otwarte.
4. Sieci konwolucyjne potrzebują niższych learning rate niż siatka albo zabezpieczenia normalizacji przed dzieleniem przez zero.
