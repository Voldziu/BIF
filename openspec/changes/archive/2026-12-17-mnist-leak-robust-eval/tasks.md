# Tasks

## 1. Klasyfikator oceniający

- [x] 1.1 Losowanie masek łatek niezależne od obrazu: liczba łatek jednostajnie z 1..5, potem łatki bez zwracania, z jawnie podanego generatora (decyzja 1). Weryfikacja: test, że każda maska ma od 1 do 5 łatek, że rozmiary 1..5 są równoliczne w granicach błędu losowego na 50 000 losowań oraz że dwa wywołania z tym samym ziarnem dają te same maski.
- [x] 1.2 Klasyfikator oceniający o wejściu 784 piksele + 49 bitów maski i jego uczenie na części treningowej 3 vs 8 z maskami losowanymi w każdym kroku; zapis wag w `outputs/importance-network/` z seedem w nazwie, pominięcie uczenia przy istniejącym pliku, `--force` uczy ponownie. Weryfikacja: test scenariusza „Powtarzalność” na skróconym uczeniu (identyczne wagi dla tego samego seeda); test, że zbiór testowy nie jest wczytywany do uczenia; test scenariusza „Maska niezależna od etykiety” (częstość każdej łatki w maskach taka sama dla obu klas w granicach błędu losowego).
- [x] 1.3 Pojęcia „wystarczalność treści”, „wierność względem g” i „klasyfikator oceniający” w `GLOSSARY.md`, obok istniejącego „Label leak”. Weryfikacja: trzy wpisy w sekcji Evaluation, każdy z jednym zdaniem definicji zgodnym z design.md.

## 2. Miary

- [x] 2.1 Wystarczalność treści dla maski n × 49 (decyzja 2): piksele poza maską zerowane, accuracy klasyfikatora oceniającego w trybie `eval` względem prawdziwej etykiety. Weryfikacja: test na spreparowanym klasyfikatorze, że wynik zależy tylko od pikseli pod maską i od maski; test scenariusza „Wybór niezależny od obrazu” (dla jednej maski wspólnej dla wszystkich obrazów permutacja masek między obrazami nie zmienia wyniku).
- [x] 2.2 Wierność względem g (decyzja 3): zmiana klasy i spadek pewności po wyzerowaniu łatek z maski, względem odpowiedzi g na pełnym obrazie. Weryfikacja: testy scenariuszy „Usunięcie niczego nie zmienia odpowiedzi” (maska na pustych łatkach daje spadek 0) i „Punkt odniesienia to odpowiedź g” (spreparowany g mylący się na pełnym obrazie); test, że usunięcie wszystkich łatek z tuszem daje spadek równy c(x) − c′(obraz zerowy).
- [x] 2.3 Poziomy odniesienia (decyzja 4): k łatek losowych oraz k losowych łatek z tuszem, z generatora zależnego tylko od seeda. Weryfikacja: testy scenariuszy „Losowanie nie wpływa na kandydatów” (stan globalnego RNG torcha i numpy identyczny przed i po) i „Obraz z mniej niż k łatkami z tuszem”.
- [x] 2.4 Diagnostyka (decyzja 5): koder etykiety z dwiema rozłącznymi pulami łatek, zamiana maski z obrazem przeciwnej klasy, sonda logistyczna na samych maskach; logika dawców i sondy przeniesiona z `docs/importance-network/leak-check/check_leak.py` do pakietu. Weryfikacja: test, że maski kodera dla dwóch klas są rozłączne i sonda daje na nich accuracy 1; test, że dawca nigdy nie jest tym samym obrazem i ma przeciwną klasę; `uv run python docs/importance-network/leak-check/check_leak.py` nadal działa i daje te same średnie co w `wynik.md`.

## 3. Przebieg i zapis

- [x] 3.1 Odporna ocena jednego (kandydat, seed): uczenie jak w `run_candidate` (ten sam g, `seed + 10000`, learning rate z `chosen_lrs`), wybór łatek przez `top_k_patch_mask`, obie miary, diagnostyka i ponownie policzone accuracy post hoc dla k = 1..5. Weryfikacja: test scenariusza „Ten sam wybór łatek co w eksperymencie architektury” na skróconym uczeniu (accuracy post hoc równe wynikowi `run_candidate` dla tych samych argumentów); test scenariusza „Brak wyników etapu 1” (błąd wskazujący brakujący etap, żadnego uczenia).
- [x] 3.2 Rekordy w `outputs/importance-network/robust.jsonl` przez `bif.reproduce.store` (decyzja 6): jeden na (kandydat, seed, k), poziomy odniesienia i koder pod nazwami zastrzeżonymi, liczone raz na seed. Weryfikacja: test scenariusza „Wznowienie po przerwaniu” z podmienionym uczeniem (drugi start liczy tylko brakujące; `--force` liczy wszystkie); test, że nazwy zastrzeżone nie kolidują z 13 kandydatami.
- [x] 3.3 Opcja `--robust` w `bif-importance-network`, współpracująca z `--candidates`, `--seeds`, `--threads-per-job`, `--force`; ostrzeżenie zamiast porównania z etapem 2, gdy odcisk środowiska jest inny niż w `results.jsonl` (decyzja 8). Weryfikacja: `uv run bif-importance-network --robust --candidates global --seeds 0 --classifier-epochs 1 --switch-epochs 1` kończy się bez błędu i zapisuje 5 rekordów kandydata do pliku tymczasowego; README opisuje tryb i komenda z README działa tak, jak zapisano.

## 4. Kryterium i raport

- [x] 4.1 Funkcje kryterium w `analysis.py` przyjmują pole miary (decyzja 7); kryterium odporne osobno dla wystarczalności treści i spadku pewności; zwycięzca odporny. Weryfikacja: testy scenariuszy „Kandydat spełnia jedno kryterium” i „Brak zwycięzcy odpornego” na spreparowanych rekordach; istniejące testy kryterium i zwycięzcy eksperymentu architektury przechodzą bez zmian.
- [x] 4.2 Raport `docs/importance-network/mnist-robust-eval.md` przez `--robust --report`: tabela 13 kandydatów posortowana po mnożeniach-dodawaniach z obiema miarami, poziomami odniesienia i accuracy post hoc dla porównania; oba statusy; zwycięzca odporny albo jego brak; tabela diagnostyki z koderem etykiety; największa różnica między klasyfikatorami oceniającymi z seedem 0 i 1; oznaczenie przebiegów z NaN; uwaga o learning rate wybranym starą miarą. Weryfikacja: testy raportu na spreparowanych rekordach (komplet, brak wyników kandydata, scenariusz „Diagnostyka nie zmienia statusu”, scenariusz „Koder etykiety w raporcie”); raport jest deterministyczny dla tego samego pliku wyników.

## 5. Uruchomienie i integracja

- [x] 5.1 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą, w tym referencja xor (`--seed 0`, MCC = 0.3476388888888889).
- [x] 5.2 Tab. 4 bez zmian: `uv run bif-reproduce --cells mnist --force` do tymczasowego pliku wyników, 2 wątki. Weryfikacja: wartości dla seedów 0..4 i k = 1..5 identyczne z `outputs/reproduction/results.jsonl` (seed 0: 0.7913306451612904, 0.9390120967741935, 0.9788306451612904, 0.9858870967741935, 0.9863911290322581).
- [x] 5.3 Pełna odporna ocena: `uv run bif-importance-network --robust` (2 wątki, klasyfikator oceniający z seedem 0 i 1) i `--robust --report`. Weryfikacja: 325 ponownie policzonych accuracy post hoc równe bit w bit rekordom etapu `test` w `results.jsonl` (scenariusz „Zgodność z etapem 2”); suma kontrolna `results.jsonl` i `git diff docs/importance-network/mnist-architecture.md` bez zmian (scenariusz „Pliki eksperymentu architektury nietknięte”); raport zawiera 13 kandydatów; w `git status` z `outputs/` nic się nie pojawia.
- [x] 5.4 Wnioski dopisane ręcznie w `docs/importance-network/wnioski.md`: czy nowa miara jest odporna (koder, zamiana), jak zmienia się ranking kandydatów względem accuracy post hoc, czy jest zwycięzca odporny, co z tego wynika dla zmiany o rozmiarze łatki. Weryfikacja: sekcja odwołuje się do liczb z `mnist-robust-eval.md`, a punkt 2 sekcji „Co z tego wynika dla dalszych zmian” jest zaktualizowany.

## Workflow follow-up

- Zarchiwizować change (`/opsx:archive`) i zacommitować razem z archiwum.
- Następna zmiana: rozmiar łatki, oceniany nowymi miarami.
