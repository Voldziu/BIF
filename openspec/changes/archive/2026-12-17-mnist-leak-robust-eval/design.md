# Design

## Context

Motywacja: proposal.md, sekcja Why. Stan kodu, na którym opiera się projekt:

- **Model g** (`BigBinarizedMnistNet`, 784-300-300-1) jest uczony na pełnych obrazach. W `forward` nie używa BatchNorm, więc jego odpowiedź nie zależy od trybu ani od składu batcha. W ewaluacji nie bierze dziś udziału.
- **Klasyfikator post hoc** (`BinarizedTestClassifier`, zapisane wagi `bin_classifier_a3_b8.pt`) też jest uczony na pełnych obrazach. Obraz z k łatkami jest dla niego spoza rozkładu uczenia.
- **Piksele** to skala szarości w [0, 1]; tło ma wartość 0. Wyzerowana łatka jest więc nie do odróżnienia od łatki, która była pusta.
- **Sieci ważności nie są zapisywane.** `outputs/importance-network/results.jsonl` ma tylko liczby. Uczenie jest deterministyczne (`train_shared_g`, potem `set_seed(seed + 10000)` przed kandydatem), co test wycieku potwierdził: jego kolumna `own` zgadza się z zapisanym etapem 2.
- **Wybór łatek** przy remisach robi `top_k_patch_mask` (decyzja 8a poprzedniej zmiany).

Mechanizm wycieku różni się u nas od opisanego przez Jethani i in. Tam predyktor uczy się razem z selektorem i oba uzgadniają kod. U nas g i klasyfikator post hoc są zamrożone i uczone bez masek. Skutek jest ten sam: wynik zależy od położenia łatek, a położenie jest funkcją całego obrazu, więc sieć ważności, która sama rozpoznaje cyfrę, dostaje wysoką ocenę niezależnie od treści łatek.

Z pracy Jethani i in. potwierdzone w tekście: tytuł, autorzy, AISTATS 2021; klasyfikator oceniający uczony na maskach losowanych niezależnie od x z rozkładu Bernoulliego(0.5), z prawdziwą etykietą jako celem; pominięte cechy zastępowane znacznikiem spoza przestrzeni cech. Nazw metryk (eACC, eAUROC) i szczegółów ich eksperymentu na MNIST nie udało się potwierdzić w tekście, więc projekt się na nie nie powołuje.

## Goals / Non-Goals

**Goals:**

- Miara treści, której nie da się podnieść samym położeniem łatek.
- Miara względem g, czyli modelu, który faktycznie wyjaśniamy.
- Ocena tych samych sieci ważności co w etapie 2, żeby stare i nowe liczby dało się zestawić wiersz w wiersz.
- Dowód, że nowa miara robi to, co ma: diagnostyka na koderze etykiety i na zamianie łatek.

**Non-Goals:**

- Zmiana uczenia sieci ważności. Sieci są te same; zmienia się tylko ocena.
- Strojenie learning rate pod nowe miary. Learning rate zostaje z etapu 1, choć był wybierany starą miarą (ryzyko opisane niżej).
- Wariant „zostaw tylko k łatek i zapytaj g”. To twarda wersja celu uczenia sieci ważności i ma tę samą wadę co accuracy post hoc: g nie był uczony na maskach.
- Zmiana rekordów i raportu eksperymentu architektury.

## Decisions

### 1. Klasyfikator oceniający: maski losowe, rozmiar 1..5

Architektura jak `BinarizedTestClassifier` (dwie warstwy ukryte po 300, BatchNorm), ale wejście ma 784 piksele i 49 bitów maski. Uczenie na części treningowej 3 vs 8, hiperparametry jak przy oryginalnym klasyfikatorze post hoc (30 epok, lr 3e-4, zanik 0.9, batch 64). Dla każdego obrazu w każdym kroku: n losowane jednostajnie z {1, …, 5}, potem n łatek losowanych jednostajnie bez zwracania; reszta pikseli zerowana. Przy ocenie klasyfikator działa w trybie `eval`.

- **Dlaczego nie Bernoulli(0.5) jak w EVAL-X:** dałby średnio 24,5 z 49 łatek, a maski z co najwyżej 5 łatkami praktycznie by się nie pojawiały. Oceniamy wyłącznie k = 1..5, więc klasyfikator musi być uczony właśnie tam.
- **Dlaczego nie jednostajnie po 0..49:** na rozmiary 1..5 przypadałoby 10% próbek. Rozmiary powyżej 5 nie są nigdzie używane.
- **Dlaczego maska na wejściu:** bez niej klasyfikator nie odróżnia łatki usuniętej od pustej. To odpowiednik znacznika spoza przestrzeni cech z EVAL-X. Maska nie otwiera wycieku, bo w uczeniu jest niezależna od etykiety: klasyfikator nie ma się z czego nauczyć, że położenie koduje klasę.
- **Dlaczego prawdziwa etykieta, nie odpowiedź g:** ta miara ma mówić, ile informacji o klasie jest w treści łatek. Zgodność z g mierzy osobno decyzja 3.

Wagi zapisywane w `outputs/importance-network/` pod nazwą zawierającą seed; uczenie pomijane, gdy plik istnieje, chyba że podano `--force`.

### 2. Wystarczalność treści

Dla kandydata, seeda i k: maska `top_k_patch_mask(selection, k)` na zbiorze testowym, piksele poza maską zerowane, accuracy klasyfikatora oceniającego względem prawdziwej etykiety. Poziom odniesienia: to samo dla k łatek losowanych jednostajnie.

Wyniki główne liczy klasyfikator oceniający z seedem 0. Drugi, z seedem 1, służy tylko do sprawdzenia stabilności: raport podaje największą różnicę średnich między nimi (po kandydatach i k). Alternatywa „osobny klasyfikator na każdy seed przebiegu” mieszałaby zmienność sieci ważności ze zmiennością miary.

### 3. Wierność względem g: usuwanie łatek

Dla obrazu x: p = sigmoid(g(x)), klasa ŷ = (p > 0.5), pewność c(x) = p dla ŷ = 1 i 1 − p dla ŷ = 0. Po wyzerowaniu k wskazanych łatek dostajemy x′. Raportowane:

- **zmiana klasy**: odsetek obrazów, w których klasa g dla x′ jest inna niż ŷ;
- **spadek pewności**: średnia z c(x) − c′(x′), gdzie c′ to prawdopodobieństwo tej samej klasy ŷ dla x′.

Kryterium odporne używa spadku pewności, bo przy k ≤ 5 zmiana klasy może być rzadka i wtedy rozróżnia kandydatów słabo. Model g to współdzielony g danego seeda, ten sam, na którym uczono kandydata.

Poziomy odniesienia: k łatek losowanych jednostajnie oraz k łatek losowanych spośród łatek z tuszem (jakikolwiek piksel > 0). Drugi jest ostrzejszy: większość z 49 łatek to tło, więc losowe usuwanie zwykle nic nie zmienia i każdy kandydat wyglądałby na nim dobrze.

- **Dlaczego usuwanie, a nie zostawianie:** przy usuwaniu k ≤ 5 łatek obraz pozostaje bliski rozkładowi uczenia g. Przy zostawianiu k łatek g dostaje niemal pusty obraz.
- **Dlaczego bez douczania g na usuniętych łatkach (ROAR):** zmieniłoby to model, który wyjaśniamy.

### 4. Losowość poziomów odniesienia i diagnostyki

Osobny generator `np.random.default_rng` z ziarnem pochodnym od seeda, tworzony po zakończeniu uczenia i wyboru łatek kandydata. Globalny RNG torcha i numpy nie jest ruszany, więc dodanie poziomów odniesienia nie zmienia żadnego wyniku kandydata. Poziomy odniesienia zależą tylko od seeda i k, więc są liczone raz na seed, nie na kandydata.

### 5. Diagnostyka poprawności miary

- **Koder etykiety:** sztuczny wybór łatek zależny tylko od prawdziwej klasy. Dla trójek k łatek losowanych z jednej puli, dla ósemek z drugiej, rozłącznej; pule dzielą 49 łatek według parzystości indeksu, żeby żadna nie pokrywała się z konkretnym obszarem obrazu. Sonda na samych maskach daje tu z konstrukcji 1. Raport pokazuje jego accuracy post hoc i wystarczalność treści obok poziomu losowego. Oczekiwanie: wystarczalność treści blisko poziomu losowego. To oczekiwanie nie jest wymaganiem ze spec, bo accuracy progowane na 0.5 jest przy wyjściach bliskich a priori niestabilne.
- **Zamiana z przeciwną klasą:** maska dawcy z przeciwnej klasy (jak `swap_opp` w teście wycieku), oceniona klasyfikatorem oceniającym. Jeśli miara jest odporna, wynik nie spada wyraźnie poniżej 0.5, czyli klasyfikator nie przewiduje klasy dawcy.
- **Sonda na samych maskach:** regresja logistyczna na maskach n × 49, jak `mask_only` w teście wycieku, uczona na części treningowej.

Logika dawców i sondy przechodzi z `docs/importance-network/leak-check/check_leak.py` do pakietu; skrypt zostaje jako zapis tamtego testu.

### 6. Osobny plik wyników i osobny raport

Jeden rekord na (kandydat, seed, k) w `outputs/importance-network/robust.jsonl`, przez `bif.reproduce.store`, z tymi samymi polami środowiska co dotąd (wątki, odcisk środowiska, commit, znacznik czasu, `cell_id`, `hp_hash`). Pola wyniku: accuracy post hoc (ponownie policzone), wystarczalność treści, zmiana klasy, spadek pewności, wystarczalność po zamianie, accuracy sondy. Poziomy odniesienia i koder to rekordy z nazwą zastrzeżoną zamiast kandydata.

- **Dlaczego nie nowe pola w `results.jsonl`:** tamten plik ma 740 rekordów z ustalonym schematem i raport, który ma zostać bez zmian. Dopisywanie pól wymagałoby migracji albo dwóch kształtów rekordu w jednym pliku.

Tryb uruchamia opcja `--robust` komendy `bif-importance-network`; `--robust --report` generuje `docs/importance-network/mnist-robust-eval.md`. Opcje `--candidates`, `--seeds`, `--threads-per-job`, `--force` działają jak dotąd. Learning rate kandydata jest brany z `results.jsonl` przez istniejące `chosen_lrs`.

### 7. Kryterium odporne

Ta sama reguła co decyzja 6 poprzedniej zmiany, max(2·σ_ref, 0.01) względem `mlp-paper`, zastosowana osobno do wystarczalności treści i do spadku pewności. Istniejące funkcje w `analysis.py` przyjmują nazwę pola miary zamiast zakładać `value`. Dla spadku pewności dolny próg 0.01 jest w jednostkach prawdopodobieństwa.

`mlp-paper` zostaje referencją, bo pytanie brzmi nadal „czy mniejsza sieć jest nie gorsza od sieci z papera”. Jeśli `mlp-paper` wypadnie w nowych miarach słabo, kryterium spełni wielu kandydatów i raport to pokaże; to byłby wynik, nie błąd.

### 8. Zgodność wyników

- Tab. 4: `uv run bif-reproduce --cells mnist --force` do pliku tymczasowego, 2 wątki; seed 0 daje 0.7913306451612904, 0.9390120967741935, 0.9788306451612904, 0.9858870967741935, 0.9863911290322581 dla k = 1..5, a seedy 1..4 wartości identyczne z `outputs/reproduction/results.jsonl`.
- xor: `--seed 0`, MCC = 0.3476388888888889 (`tests/test_smoke.py`).
- Te same sieci ważności: ponownie policzone accuracy post hoc każdego z 325 rekordów (13 kandydatów, 5 seedów, 5 k) równe bit w bit rekordom etapu `test` w `results.jsonl`. Porównanie ma sens tylko w środowisku `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`, w którym tamte rekordy powstały; w innym środowisku tryb ostrzega i nie porównuje.
- `results.jsonl` i `mnist-architecture.md` bez różnicy po przebiegu (`git diff` dla raportu, suma kontrolna dla pliku wyników).

## Risks / Trade-offs

- [Przy k = 1 lub 2 klasyfikator oceniający może być bliski poziomu losowego dla wszystkich, więc miara nie rozróżni kandydatów] → raport podaje poziom losowy obok każdej wartości; brak rozróżnienia przy małych k jest raportowany wprost, a kryterium i tak wymaga wszystkich k.
- [Usunięcie do 5 łatek może prawie nie zmieniać odpowiedzi g] → dlatego główną wielkością jest spadek pewności, a nie zmiana klasy, i dlatego jest odniesienie do losowych łatek z tuszem.
- [Obraz z usuniętymi łatkami jest poza rozkładem uczenia g] → znane ograniczenie testów usuwania; opisane w raporcie, bez douczania g.
- [Learning rate był wybierany starą miarą, co faworyzuje ustawienia sprzyjające wyciekowi] → poza zakresem; raport zaznacza to przy tabeli, a `wnioski.md` traktuje jako otwarte.
- [NaN w 4 przebiegach `cnn-wide-half` i `cnn-neigh-half`] → te same przebiegi dadzą bezwartościowe wybory łatek także w nowych miarach; raport oznacza je tak jak raport architektury.
- [Jeden klasyfikator oceniający to jedna realizacja miary] → drugi seed i raportowana największa różnica.
- [Wniosek dotyczy jednego zadania, 3 vs 8, i łatek 4x4] → bez uogólnień w raporcie; rozmiar łatki to następna zmiana.

## Open Questions

- Czy oprócz accuracy podawać średnią log-wiarygodność klasyfikatora oceniającego. Byłaby stabilniejsza przy wyjściach bliskich 0.5. Można dodać po pierwszym przebiegu bez zmiany spec.
- Czy dla L2X i INVASE z Tab. 4 policzyć te same miary. Wymaga wyciągnięcia ich wyborów łatek z kodu w `experiments/` (TF1); osobna zmiana.
