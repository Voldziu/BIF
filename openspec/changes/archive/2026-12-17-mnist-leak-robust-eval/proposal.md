# Proposal

## Why

Eksperyment architektury sieci ważności ocenia kandydatów przez accuracy post hoc. Test wycieku (`docs/importance-network/leak-check/wynik.md`) pokazał, że ta miara nie odróżnia treści wybranych łatek od ich położenia: sama lista łatek wybranych przez `mlp-paper` wystarcza do rozpoznania klasy z accuracy 0.985, także dla jednej łatki, a po podstawieniu łatek wybranych dla obrazu przeciwnej klasy accuracy spada do 0.254. Wniosek „mniejsza sieć nie wystarcza” jest przez to nieuprawniony, a planowany eksperyment z rozmiarem łatki miałby tę samą wadę.

Brakuje też jakiejkolwiek oceny względem modelu g. Model g służy dziś tylko do uczenia sieci ważności; w ewaluacji nie bierze udziału, więc nie wiemy, czy wskazane łatki są tymi, z których g korzysta.

## What Changes

- Nowa miara **wystarczalności treści**: accuracy osobnego klasyfikatora oceniającego, uczonego na obrazach z losowo wybranymi łatkami. W jego uczeniu wybór łatek nie zależy od obrazu, więc klasyfikator nie może odczytać klasy z tego, które łatki wybrała sieć ważności. Pomysł pochodzi z miary EVAL-X (Jethani i in., AISTATS 2021, arXiv:2103.01890), dostosowanej do łatek i do małych k.
- Nowa miara **wierności względem g**: wskazane łatki są usuwane z obrazu i mierzona jest zmiana odpowiedzi g względem jego odpowiedzi na pełnym obrazie. Punktem odniesienia jest odpowiedź g, nie prawdziwa etykieta.
- Dla obu miar poziomy odniesienia z losowo wybranych łatek; dla wierności dodatkowo z losowych łatek zawierających tusz.
- Ponowna ocena 13 kandydatów eksperymentu architektury obiema miarami, na tych samych sieciach ważności (ten sam seed, ten sam learning rate z etapu 2, zbiór testowy, seedy 0..4).
- Kryterium odporne: tolerancja max(2·σ, 0.01) względem `mlp-paper`, stosowana osobno do każdej z dwóch miar. Raport podaje, kto je spełnia i kto przy najmniejszym koszcie spełnia oba.
- Diagnostyka poprawności samej miary: syntetyczny „koder etykiety” (wybór łatek zależny tylko od klasy) oraz test zamiany łatek z obrazem przeciwnej klasy, oceniane starą i nową miarą.
- Komenda `bif-importance-network` dostaje tryb odpornej oceny i osobny raport `docs/importance-network/mnist-robust-eval.md`. Surowe wyniki trafiają do `outputs/importance-network/`.

Poza zakresem: rozmiar łatki (następna zmiana, już z nowymi miarami), ponowne strojenie learning rate pod nowe miary, ocena L2X i INVASE nowymi miarami, zmiana sposobu uczenia sieci ważności (odpowiednik REAL-X), rozdzielenie głębokości od BatchNorm.

**Wpływ na wyniki eksperymentów:** wyniki z papera się nie zmieniają. Tab. 4 (MNIST 3 vs 8) liczy się tą samą ścieżką i tym samym klasyfikatorem post hoc co dotąd; raport reprodukcji i bilans 22/38 pozostają bez zmian. Referencja xor (`--seed 0`, MCC = 0.3476388888888889) bez zmian. Wyniki eksperymentu architektury (`results.jsonl`, raport `mnist-architecture.md`, dotychczasowe kryterium i brak zwycięzcy) też się nie zmieniają: nowe miary są liczone obok i trafiają do osobnego pliku i raportu. Nowe liczby nie mają odpowiednika w paperze.

## Capabilities

### New Capabilities

Brak.

### Modified Capabilities

- `importance-network-experiments`: dochodzą wymagania o odpornej ocenie kandydatów (klasyfikator oceniający z losowymi maskami, wystarczalność treści, wierność względem g, poziomy odniesienia, kryterium odporne, diagnostyka miary, zapis i raport). Dotychczasowe wymagania zostają bez zmian.

## Impact

- Kod: nowy moduł miar w `src/bif/importance_network/`; rozszerzenie `cli.py` i modułu raportu o tryb odpornej oceny; ponowne użycie `train_shared_g`, `build_network`, `train_selector`, `top_k_patch_mask` i zapisu wyników z `bif.reproduce.store`. Kod `src/bif/mnist/` bez zmian.
- Zależności: `scikit-learn` (już zainstalowany, używany przez test wycieku) dla sondy na samych maskach. Bez nowych pakietów.
- Testy: uczenie klasyfikatora oceniającego na losowych maskach, obie miary na spreparowanych sieciach, poziomy odniesienia, kryterium odporne, raport, zgodność accuracy post hoc z zapisanymi wynikami etapu 2.
- Dane: `outputs/importance-network/robust.jsonl` i wagi klasyfikatora oceniającego (gitignored); generowany `docs/importance-network/mnist-robust-eval.md`.
- Dokumentacja: README (nowy tryb komendy), `GLOSSARY.md` (trzy nowe pojęcia: wystarczalność treści, wierność względem g, klasyfikator oceniający), `docs/importance-network/wnioski.md` (wnioski po przebiegu).
- Czas: 65 uczeń sieci ważności (około 5 minut, jak etap 2 poprzedniego eksperymentu) i dwa uczenia klasyfikatora oceniającego; szacunkowo poniżej 15 minut na jednym procesie z 2 wątkami.
