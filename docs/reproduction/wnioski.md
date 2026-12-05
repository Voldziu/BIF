# Wnioski z reprodukcji BIF (arXiv:2010.13872v2, rozdz. 5)

Stan na 2026-11-15, gałąź `refactor` (commity `22ba62c`, `aca951a`, `ef2f2be`). Liczby pochodzą z generowanego raportu [bif-paper-results.md](bif-paper-results.md): 5 seedów (0–4), 2 wątki torch, MacBook M5 Pro, CPU. Ten plik jest pisany ręcznie i nie jest nadpisywany przez `bif-reproduce --report`.

## 1. Bilans

Komórka jest zgodna, gdy jej status to ZGODNE albo LEPSZE (tolerancja = max(2·σ papera, próg)).

| Tabela papera | Bazowe hiperparametry | Najlepsze (po strojeniu) |
|---|---|---|
| Tab. 1 – dane syntetyczne (MCC) | 8 / 15 | 9 / 15 |
| Tab. 2 – adult i credit (accuracy top-k) | 9 / 18 | 14 / 18 |
| Tab. 4 – MNIST 3 vs 8 | 5 / 5 | 5 / 5 |
| **Razem** | **22 / 38** | **28 / 38** |

Strojenie (siatka lr × alpha × epochs) wybiera konfigurację na seedzie 0 na zbiorze testowym, więc wynik 28/38 jest optymistyczny. Za miarę reprodukcji przyjmujemy 22/38.

## 2. Tezy papera i werdykt

| Teza papera | Werdykt | Uzasadnienie |
|---|---|---|
| A. BIF global znajduje właściwe cechy Syn1–3 | potwierdzona | MCC 1.000 na każdym seedzie dla Syn1–3 (paper: 1.0 / 1.0 / 0.85) |
| B. BIF local wyprzedza L2X/INVASE o 10–20 pp na Syn4–6 | częściowo | Syn4 i Syn5 (samp 0.856 i 0.844 wobec L2X 0.660 i 0.645) tak; Syn6 samp 0.639 jest poniżej L2X (0.738), a pe 0.818 powyżej |
| C. Sampling i point estimate dają podobne wyniki | nierozstrzygnięta | na bazowych hiperparametrach różnice do 51 pp; ich źródłem była konfiguracja pe pożyczona od samplingu. pe z własną konfiguracją (strojenie na walidacji) zbliża się do papera, a sampling bez KL, jak u autorów, w naszym środowisku kończy się NaN (sekcja 3.7) |
| D. Rys. 2: Syn3 ma większą niepewność niż Syn2 | formalnie tak, słabo | Σσ 1.193 wobec 1.165 (paper 0.49 wobec 0.25); wagi xor 0.19 / 0.19 zamiast 0.50 / 0.50 |
| E. BIF local na adult i credit (Tab. 2) | potwierdzona | adult w obu wariantach, credit w wariancie z `params.yml` (samp + KL); wariant z Appendix B.1 (pe bez KL) na credit niestabilny |
| F. BIF global na adult i credit (Tab. 2) | częściowo | credit po strojeniu zgodny; adult nie; dla k = 1 wynik papera jest powyżej górnej granicy osiągalnej w protokole kodu |
| G. MNIST 3 vs 8, k = 1..5 (Tab. 4) | potwierdzona | 5/5 zgodnych bez strojenia (np. k = 1: 0.802 wobec 0.788) |

Liczby L2X, INVASE, SHAP i LIME pochodzą z papera; tych metod nie uruchamialiśmy.

## 3. Wnioski

### 3.1. Opublikowany kod nie jest kodem, który dał liczby z papera

- **Zły model g dla Syn2.** Checkpoint `orange_skin_..._acc_1.00.npy` (commit autorów z 2023-03) był trenowany na `orange_skin_mean5` i na Syn2 zawsze przewiduje klasę 0. Poprawny plik (`acc_0.96`) leżał obok. Naprawione w `aca951a`.
- **pe z KL nie może działać.** Konfiguracja z `params.yml` dla inst-pe (KL = 1) w kodzie autorów zamienia wagi sieci ważności w NaN: annealing liczony z numeru epoki daje wagę KL 0, a 0·inf = NaN. Ewaluacja zamieniała NaN na ranking „ostatnich k cech”, stąd MCC −0.571 / −0.180 / 0.610 identyczne na każdym seedzie. Naprawione w `22ba62c`.
- **Ewaluacja global danych rzeczywistych.** Funkcja `train_network.test`, którą według kodu liczono global, w opublikowanej wersji się nie uruchamiała. Plik `global_ranks` zawiera rankingi pięciu metod, a nie seedów BIF. Dla k = 1 paper podaje więcej niż najlepszy możliwy wybór cech w protokole kodu: adult 0.782 > 0.776, credit 0.961 > 0.945 (`ef2f2be`, sekcja „górna granica” w raporcie).
- **Brakujące hiperparametry.** `params.yml` ma jeden wariant na dataset; pozostałe warianty liczymy na hiperparametrach bazowych. Appendix B.1 opisuje pe bez KL, co pasuje do adult, ale credit odtwarza się tylko w konfiguracji z `params.yml`.

Reprodukcję należy więc rozumieć jako zgodność zachowania metody tam, gdzie opublikowany kod jest kompletny, a nie jako odtworzenie dokładnych liczb papera.

### 3.2. Wyniki zależą od nieopisanych hiperparametrów

Sześć komórek przechodzi na zgodne dopiero po strojeniu na zbiorze testowym, np. xor inst-pe z 0.616 na 0.982, credit global k = 1 z 0.832 na 0.945. Dla tych komórek liczba z papera jest w praktyce funkcją doboru hiperparametrów, którego paper nie opisuje.

### 3.3. Paper zaniża rozrzut między przebiegami

Paper podaje σ = 0 tam, gdzie obserwujemy duży rozrzut między seedami: xor inst-samp 0.727 ± 0.360 (bazowe), Syn2 inst-pe 0.784 ± 0.283 (po strojeniu), Syn6 inst-samp 0.639 ± 0.204. Częściowo jest to efekt kodu: loadery i generatory danych same ustawiają `np.random.seed(0)`, więc seed zmienia tylko inicjalizację torch, a nie dane ani ich kolejność. Pięć przebiegów w paperze mogło być mniej niezależnych, niż sugeruje σ.

### 3.4. Słabość lokalnego wyboru cech: S koduje etykietę

Sieć ważności potrafi zakodować etykietę w samym wektorze ważności S zamiast wskazać właściwe cechy. Mierzymy to wskaźnikiem leak: różnicą częstości wyboru cech między klasami (dla Syn1–3 prawdziwe cechy są takie same dla obu klas, więc leak powinien być bliski 0).

- Syn3 inst-samp: seedy z leak 1.39–1.74 mają MCC 0.50–0.54, seedy z leak 0.26–0.86 mają MCC 0.78–0.80.
- Syn2 inst-pe: leak ≈ 5, czyli prawie rozłączne zbiory cech dla obu klas.

Sprzyja temu to, że model g nie jest zamrożony tak, jak twierdzi paper: jego BatchNorm uczy się dalej i normalizuje statystykami batcha. Pełne zamrożenie g nie pomaga jednak równomiernie (xor inst-pe 1.000, ale Syn4 i Syn6 się rozpadają), bo x·S jest przeskalowane o ~1/d i uczony BatchNorm to kompensuje. Jest to cecha metody, a nie błąd kodu, i dobry punkt wyjścia do porównania BIF z innymi metodami w pracy.

### 3.5. Niepewność (Rys. 2) jest słabo potwierdzona

Nasze rozkłady Dirichleta wariantu global są kilka razy mniej skupione niż w paperze (xor: 0.19 / 0.19 na prawdziwych cechach zamiast 0.50 / 0.50; Σσ ok. 1.17 zamiast 0.25–0.49), a różnica Σσ między Syn3 i Syn2 to 0.03. Teza o niepewności, główny argument za podejściem bayesowskim, zależy od długości uczenia wektora globalnego i przy naszych hiperparametrach jest na granicy.

### 3.6. Co jest solidne

- global na Syn1–3 (MCC 1.0);
- local na adult (oba warianty) i credit (wariant z `params.yml`);
- MNIST 3 vs 8 (5/5 bez strojenia);
- BIF samp na Syn4–5 wyraźnie lepszy od L2X/INVASE z papera.

Te wyniki można przedstawiać jako odtworzone.

### 3.7. Point estimate i sampling z własnymi konfiguracjami

Stan na 2026-11-19, change `variant-configs-table1`.

**Skąd brała się różnica pe–samp.**
- `params.yml` powstał w 2023, po papierze, i ma jedną konfigurację na dataset: sampling z KL (dla Syn2 konfigurację globalną).
- Nasz wariant pe tylko przełączał na niej flagi.
- Autorzy w 2020 stroili oba warianty osobno, bez KL (foldery wyników `sampling_nokl` i `point_nokl`, siatki w `parameters.txt` w historii gita; szczegóły w REFACTOR_PROBLEMS.md).

**Co zrobiliśmy.**
- `bif-reproduce --tune-val`: siatki autorów, osobno dla każdego wariantu, bez KL.
- Wybór na zbiorze walidacyjnym wydzielonym z części treningowej (średnia z seedów 0 i 1), wynik na niezmienionym zbiorze testowym dla seedów 0–4.
- Całość dla 12 komórek trwała 30 min.
- Wskaźnik leak w raporcie to suma różnic częstości wyboru cech między klasami. Dla prawdziwych cech Syn1–3 wynosi 0.

| Komórka | pe bazowe → pe (val) | paper pe | leak pe: bazowe → val | samp bez KL (val) | samp bazowe (z KL) |
|---|---|---|---|---|---|
| Syn1 | 0.616 → **0.941** | 1.00 | 0.51 → 0.04 | 0.716 (1 seed NaN) | 0.727 |
| Syn2 | 0.556 → **0.948** | 1.00 | 3.64 → 0.24 | 0.440 | 0.044 |
| Syn3 | 0.556 → 0.640 | 0.829 | 1.31 → 0.18 | 0.353 | 0.681 |
| Syn4 | 0.645 → **0.805** | 0.840 | 0.61 → 0.25 | 4 z 5 seedów NaN | 0.856 |
| Syn5 | 0.748 → 0.774 | 0.790 | 0.20 → 0.20 | 4 z 5 seedów NaN | 0.844 |
| Syn6 | 0.818 → 0.733 | 0.856 | 0.26 → 0.23 | 4 z 5 seedów NaN | 0.639 |

**Wnioski.**
1. **pe z własną konfiguracją zbliża się do papera** na Syn1, Syn2 i Syn4 (różnica 3,5–6 pp zamiast 19–44 pp). Na Syn5 jest zgodny już wcześniej.
   - Wyciek etykiety spada przy tym kilkukrotnie. Niższy wyciek idzie w parze z wyższym MCC, co potwierdza mechanizm z sekcji 3.4.
   - Główną przyczyną różnicy pe–samp była więc konfiguracja, nie estymator.
2. **Sampling bez KL, czyli tak, jak liczyli autorzy, jest w naszym kodzie niestabilny.**
   - φ spada do 0, gradient próbki Gamma staje się nieskończony i przebieg kończy się NaN. Na pełnym zbiorze treningowym dotyczy to 4 z 5 seedów na Syn4–6, choć na walidacji (krótszy trening) te konfiguracje działały.
   - Bez NaN sampling bez KL silnie wycieka na Syn2 i Syn3 (leak 4.19 i 3.49).
   - Z KL (`params.yml`) sampling jest stabilny i na Syn3–5 lepszy. KL pełni u nas rolę stabilizatora, a nie tylko regularyzatora. Stary torch 1.4 autorów nie walidował argumentów rozkładu Gamma, więc ich przebiegi mogły zachowywać się inaczej przy φ bliskim 0.
3. **Teza C pozostaje nierozstrzygnięta.**
   - Najlepsze nasze wyniki pe (z własną konfiguracją) i samp (z KL) są blisko siebie na Syn4 i Syn5, ale pochodzą z różnych ustawień.
   - Porównania w warunkach autorów (oba warianty bez KL) nie da się w naszym środowisku przeprowadzić stabilnie.
4. **Bilans źródła `val`:** 3 z 12 komórek lokalnych ZGODNE. Kryterium jest ostre tam, gdzie paper podaje σ = 0: pe na Syn1 0.941 wobec 1.00 to ROZNICA.
5. **Co jeszcze może dzielić nas od papera** (REFACTOR_PROBLEMS.md):
   - Syn1–3 mają u nas 11 cech, w paperze 10;
   - inna szerokość sieci ważności (200 zamiast 20);
   - etykiety Syn1–3 z argmax;
   - inny wzór Syn3.

## 4. Otwarte kwestie i następne kroki

1. **Seedowanie numpy** po wczytaniu danych, aby seed zmieniał też kolejność danych. Bezpośrednio sprawdza wniosek 3.3; zmieni wszystkie wyniki tabelaryczne i referencję xor.
2. **Metody porównawcze** (L2X, INVASE, SHAP, LIME z `experiments/`) uruchomione na tych samych danych i modelach g, żeby teza B była porównaniem po obu stronach.
3. **Rys. 2 przy dłuższym uczeniu global**: czy wagi skupią się jak w paperze i czy teza o niepewności przetrwa.
4. **Wskaźnik leak** jako dodatkowa metryka przy porównaniu metod lokalnych.
5. **Siatka strojenia inst-pe bez alpha** (bez KL alpha nie ma wpływu; tylko oszczędność czasu).

## Źródła w repozytorium

- Raport: [bif-paper-results.md](bif-paper-results.md) (`uv run bif-reproduce --report`, górna granica: `--oracle`).
- Błędy kodu papera: [REFACTOR_PROBLEMS.md](../../REFACTOR_PROBLEMS.md), sekcja „Znalezione podczas reprodukcji”.
- Zmiany: `openspec/changes/archive/2026-11-15-*` (fix-inst-pe-kl-and-nan-guard, fix-orange-skin-checkpoint, report-global-oracle-bound).
- Prezentacja dla promotora (Beamer): [reprodukcja-bif.pdf](../../presentations/2026-11-23-reprodukcja-bif/reprodukcja-bif.pdf), źródło [reprodukcja-bif.tex](../../presentations/2026-11-23-reprodukcja-bif/reprodukcja-bif.tex) (`tectonic presentations/2026-11-23-reprodukcja-bif/reprodukcja-bif.tex`).
